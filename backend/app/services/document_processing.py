"""Synchronous universal document extraction, chunking, indexing and persistence."""

from __future__ import annotations

import hashlib
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, or_, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models.block import DocumentBlock
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.models.embedding import ChunkEmbedding
from app.db.session import SessionLocal
from app.services.chunking import (
    ChunkedDocument,
    ChunkingConfig,
    ChunkingError,
    OversizedGraphemeError,
    chunk_document,
)
from app.services.embeddings import EmbeddingError, EmbeddingProvider, build_embedding_provider
from app.services.extraction import (
    DocumentExtractionError,
    DocumentFormat,
    InvalidDocumentError,
    LOCATOR_SCHEMA_VERSION,
    NormalizedDocument,
    PasswordProtectedDocumentError,
    PdfPageLocator,
    create_default_registry,
    serialize_section,
    serialize_versioned_locator,
)
from app.services.pdf_extraction import InvalidPdfError, PasswordProtectedPdfError
from app.services.retrieval.semantic import prepare_chunk_embeddings
from app.services.storage import (
    StoredFileMissingError,
    StoredFilePathError,
    read_stored_file,
)
from app.services.tokenization import Tokenizer, get_default_tokenizer

logger = logging.getLogger(__name__)

PERSISTENT_PROVENANCE_VERSION = "1"


class DocumentProcessingError(Exception):
    """Base domain error for document processing."""


class DocumentNotFoundError(DocumentProcessingError):
    """Raised when the requested document does not exist."""


class DocumentBusyError(DocumentProcessingError):
    """Raised when the document is already being processed under an active lease."""


class DocumentOwnershipLostError(DocumentProcessingError):
    """Raised when this attempt no longer owns the processing lease."""


class DocumentStoredFileError(DocumentProcessingError):
    """Raised when the document's stored file cannot be read."""


@dataclass(frozen=True, slots=True)
class DocumentProcessResult:
    """Metadata returned after successful processing."""

    document_id: str
    filename: str
    status: DocumentStatus
    total_pages: int | None
    total_blocks: int
    chunk_count: int
    tokenizer_encoding: str
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    document_format: str
    extractor_name: str
    extractor_version: str
    chunker_version: str
    provenance_version: str
    embedding_status: str
    embedded_chunk_count: int
    embedding_error: str | None
    updated_at: object


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_error_message(exc: Exception) -> str:
    """Return a short client-safe failure message."""
    pdf_origin = isinstance(exc, (InvalidPdfError, PasswordProtectedPdfError)) or isinstance(
        exc.__cause__, (InvalidPdfError, PasswordProtectedPdfError)
    )
    if isinstance(exc, (PasswordProtectedDocumentError, PasswordProtectedPdfError)):
        if pdf_origin:
            return "Password-protected PDFs are not supported."
        return "Password-protected or encrypted documents are not supported."
    if isinstance(exc, (InvalidDocumentError, InvalidPdfError)):
        if pdf_origin:
            return "The stored file is not a valid PDF."
        # Extractor messages describe the problem and never contain document content.
        return f"The stored file could not be read: {exc}"
    if isinstance(exc, (StoredFileMissingError, StoredFilePathError)):
        return "The stored PDF file is missing or inaccessible."
    if isinstance(exc, OversizedGraphemeError):
        return (
            "Document contains an indivisible character sequence exceeding the "
            "configured chunk token limit."
        )
    if isinstance(exc, (DocumentExtractionError, ChunkingError)):
        return "Document extraction or chunking failed."
    return "Document processing failed."


def _tx_b_after_delete_hook() -> None:
    """Test seam invoked after chunk/block deletion inside Tx B, before inserts."""
    return None


def extract_document_bytes(
    data: bytes,
    document_format: DocumentFormat = DocumentFormat.PDF,
) -> NormalizedDocument:
    """Test-seam wrapper invoking the universal extraction registry."""
    return create_default_registry().extract(document_format, data)


def chunk_normalized_document(
    document: NormalizedDocument,
    *,
    config: ChunkingConfig,
    tokenizer: Tokenizer,
) -> ChunkedDocument:
    """Test-seam wrapper invoking the span-first universal chunking engine."""
    return chunk_document(document, config=config, tokenizer=tokenizer)


def _optional_embedding_provider() -> tuple[EmbeddingProvider | None, str | None]:
    try:
        provider = build_embedding_provider(settings)
        return provider, None
    except EmbeddingError as exc:
        return None, str(exc)


def renew_processing_lease(document_id: str, attempt_id: str) -> bool:
    """Extend the lease for ``attempt_id`` using a short independent transaction."""
    database = SessionLocal()
    try:
        now = _utc_now()
        expires = now + timedelta(seconds=settings.processing_lease_seconds)
        result = database.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.PROCESSING,
                Document.processing_attempt_id == attempt_id,
            )
            .values(processing_lease_expires_at=expires)
        )
        database.commit()
        return result.rowcount == 1
    except Exception:
        database.rollback()
        logger.exception(
            "Lease renewal failed (document_id=%s, attempt_id=%s)",
            document_id,
            attempt_id,
        )
        return False
    finally:
        database.close()


class _LeaseHeartbeat:
    """Background lease renewal that does not hold a DB transaction open."""

    def __init__(self, document_id: str, attempt_id: str) -> None:
        self.document_id = document_id
        self.attempt_id = attempt_id
        self._stop = threading.Event()
        self._ownership_lost = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        interval = settings.processing_lease_renewal_interval_seconds
        if interval <= 0:
            return
        self._thread = threading.Thread(
            target=self._run,
            name=f"lease-heartbeat-{self.document_id[:8]}",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        interval = settings.processing_lease_renewal_interval_seconds
        while not self._stop.wait(interval):
            if not renew_processing_lease(self.document_id, self.attempt_id):
                self._ownership_lost.set()
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    @property
    def ownership_lost(self) -> bool:
        return self._ownership_lost.is_set()


def _mark_document_failed(
    document_id: str,
    attempt_id: str,
    error_message: str,
) -> None:
    """Record FAILED only if ``attempt_id`` still owns the document."""
    database = SessionLocal()
    try:
        result = database.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.PROCESSING,
                Document.processing_attempt_id == attempt_id,
            )
            .values(
                status=DocumentStatus.FAILED,
                processing_error=error_message,
                processing_attempt_id=None,
                processing_started_at=None,
                processing_lease_expires_at=None,
            )
        )
        database.commit()
        if result.rowcount != 1:
            logger.info(
                "Skipped FAILED update; attempt no longer owns document "
                "(document_id=%s, attempt_id=%s)",
                document_id,
                attempt_id,
            )
    except Exception:
        database.rollback()
        logger.exception(
            "Failed to record FAILED status after processing error "
            "(document_id=%s, attempt_id=%s)",
            document_id,
            attempt_id,
        )
    finally:
        database.close()


def _claim_document(session: Session, document_id: str, attempt_id: str) -> None:
    """Atomically claim a document for ``attempt_id`` (Tx A)."""
    now = _utc_now()
    lease_expires = now + timedelta(seconds=settings.processing_lease_seconds)
    claimable = or_(
        Document.status.in_(
            (
                DocumentStatus.UPLOADED,
                DocumentStatus.PROCESSED,
                DocumentStatus.FAILED,
            )
        ),
        and_(
            Document.status == DocumentStatus.PROCESSING,
            or_(
                Document.processing_lease_expires_at.is_(None),
                Document.processing_lease_expires_at <= now,
            ),
        ),
    )
    claim = session.execute(
        update(Document)
        .where(Document.id == document_id, claimable)
        .values(
            status=DocumentStatus.PROCESSING,
            processing_error=None,
            processing_attempt_id=attempt_id,
            processing_started_at=now,
            processing_lease_expires_at=lease_expires,
        )
    )
    if claim.rowcount != 1:
        session.rollback()
        document = session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
        raise DocumentBusyError(
            f"Document '{document_id}' is already being processed."
        )
    session.commit()


def _page_number_from_locator(locator: object) -> int | None:
    if isinstance(locator, PdfPageLocator):
        return locator.page_number
    return None


def _compute_processing_signature(
    *,
    normalized: NormalizedDocument,
    chunked: ChunkedDocument,
    tokenizer_encoding: str,
) -> str:
    return "|".join(
        [
            normalized.extractor.name,
            normalized.extractor.version,
            chunked.chunker_version,
            tokenizer_encoding,
            str(chunked.chunking_config.max_tokens),
            str(chunked.chunking_config.overlap_tokens),
            PERSISTENT_PROVENANCE_VERSION,
        ]
    )


def process_document(session: Session, document_id: str) -> DocumentProcessResult:
    """Extract, chunk, verify provenance, index and persist a document."""
    attempt_id = str(uuid.uuid4())
    _claim_document(session, document_id, attempt_id)

    document = session.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    tokenizer_encoding = settings.tokenizer_encoding
    chunk_max_tokens = settings.chunk_max_tokens
    chunk_overlap_tokens = settings.chunk_overlap_tokens
    storage_path = document.storage_path
    stored_format = document.document_format
    # End the post-claim read transaction so BEGIN IMMEDIATE does not hold a
    # reserved lock across extraction, chunking and optional embedding calls.
    session.commit()

    heartbeat = _LeaseHeartbeat(document_id, attempt_id)
    heartbeat.start()
    try:
        try:
            file_bytes = read_stored_file(storage_path)
        except (StoredFileMissingError, StoredFilePathError) as exc:
            raise DocumentStoredFileError(str(exc)) from exc

        # Rows uploaded before formats were recorded at upload time are PDFs.
        try:
            document_format = DocumentFormat(stored_format or DocumentFormat.PDF.value)
        except ValueError as exc:
            raise DocumentProcessingError(
                f"Unsupported stored document format '{stored_format}'."
            ) from exc
        normalized = extract_document_bytes(file_bytes, document_format)
        tokenizer = get_default_tokenizer(tokenizer_encoding)
        config = ChunkingConfig(
            max_tokens=chunk_max_tokens,
            overlap_tokens=chunk_overlap_tokens,
        )
        chunked = chunk_normalized_document(
            normalized,
            config=config,
            tokenizer=tokenizer,
        )

        # Build ORM rows before Tx B so vector computation (if enabled) happens
        # outside the database write lock.
        block_rows: list[DocumentBlock] = []
        block_id_by_index: dict[int, str] = {}
        for block in normalized.blocks:
            block_id = str(uuid.uuid4())
            block_id_by_index[block.index] = block_id
            block_rows.append(
                DocumentBlock(
                    id=block_id,
                    document_id=document_id,
                    block_index=block.index,
                    unit=block.unit,
                    locator_schema_version=LOCATOR_SCHEMA_VERSION,
                    locator_kind=block.locator.kind,
                    locator_json=serialize_versioned_locator(block.locator),
                    section_json=serialize_section(block.section),
                    content_type=block.content_type.value,
                    has_text=block.has_text,
                    text_sha256=hashlib.sha256(block.text.encode("utf-8")).hexdigest(),
                    text=block.text,
                )
            )

        chunk_rows: list[DocumentChunk] = []
        for chunk in chunked.chunks:
            chunk_rows.append(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=document_id,
                    source_block_id=block_id_by_index[chunk.block_index],
                    chunk_index=chunk.chunk_index,
                    page_number=_page_number_from_locator(chunk.locator),
                    block_index=chunk.block_index,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    locator_schema_version=LOCATOR_SCHEMA_VERSION,
                    locator_kind=chunk.locator.kind,
                    locator_json=serialize_versioned_locator(chunk.locator),
                    section_json=serialize_section(chunk.section),
                    content_type=chunk.content_type.value,
                    text=chunk.text,
                    token_count=chunk.token_count,
                )
            )

        signature = _compute_processing_signature(
            normalized=normalized,
            chunked=chunked,
            tokenizer_encoding=tokenizer_encoding,
        )
        embedding_rows: list[ChunkEmbedding] = []
        embedding_status = "unconfigured"
        embedding_error: str | None = None
        provider, provider_err = _optional_embedding_provider()
        if provider_err is not None:
            embedding_status = "failed"
            embedding_error = provider_err
        elif provider is not None:
            if not chunk_rows:
                embedding_status = "indexed"
            else:
                try:
                    embedding_rows = prepare_chunk_embeddings(
                        document_id=document_id,
                        processing_signature=signature,
                        chunk_rows=chunk_rows,
                        provider=provider,
                    )
                    embedding_status = "indexed"
                except EmbeddingError as exc:
                    embedding_status = "failed"
                    embedding_error = str(exc)

        heartbeat.stop()
        if heartbeat.ownership_lost:
            raise DocumentOwnershipLostError(
                f"Processing lease for document '{document_id}' was lost."
            )
        # Final ownership check + lease bump in a short committed txn before Tx B.
        if not renew_processing_lease(document_id, attempt_id):
            raise DocumentOwnershipLostError(
                f"Processing lease for document '{document_id}' was lost."
            )

        # Tx B: replace blocks, chunks (triggering FTS5 sync) and embeddings atomically.
        document = session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")
        if (
            document.status != DocumentStatus.PROCESSING
            or document.processing_attempt_id != attempt_id
        ):
            raise DocumentOwnershipLostError(
                f"Processing lease for document '{document_id}' was lost."
            )

        session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        session.execute(
            delete(DocumentBlock).where(DocumentBlock.document_id == document_id)
        )
        _tx_b_after_delete_hook()

        for block_row in block_rows:
            session.add(block_row)
        session.flush()

        for chunk_row in chunk_rows:
            session.add(chunk_row)
        session.flush()

        for emb_row in embedding_rows:
            session.add(emb_row)

        # PDF table blocks share their page's locator, so pages are counted, not blocks.
        total_pages = (
            len({b.locator.page_number for b in normalized.blocks if isinstance(b.locator, PdfPageLocator)})
            if normalized.document_format is DocumentFormat.PDF
            else document.total_pages
        )

        # Conditional completion: stale attempts cannot overwrite a newer claim.
        completion = session.execute(
            update(Document)
            .where(
                Document.id == document_id,
                Document.status == DocumentStatus.PROCESSING,
                Document.processing_attempt_id == attempt_id,
            )
            .values(
                total_pages=total_pages,
                total_blocks=len(normalized.blocks),
                document_format=normalized.document_format.value,
                mime_type=normalized.mime_type,
                extractor_name=normalized.extractor.name,
                extractor_version=normalized.extractor.version,
                extractor_engine=normalized.extractor.engine,
                extractor_engine_version=normalized.extractor.engine_version,
                chunker_version=chunked.chunker_version,
                provenance_version=PERSISTENT_PROVENANCE_VERSION,
                tokenizer_encoding=tokenizer_encoding,
                chunk_max_tokens=chunk_max_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                status=DocumentStatus.PROCESSED,
                processing_error=None,
                processing_attempt_id=None,
                processing_started_at=None,
                processing_lease_expires_at=None,
            )
        )
        if completion.rowcount != 1:
            session.rollback()
            raise DocumentOwnershipLostError(
                f"Processing lease for document '{document_id}' was lost."
            )

        session.commit()
        document = session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

        return DocumentProcessResult(
            document_id=document.id,
            filename=document.filename,
            status=document.status,
            total_pages=document.total_pages,
            total_blocks=len(normalized.blocks),
            chunk_count=len(chunk_rows),
            tokenizer_encoding=tokenizer_encoding,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            document_format=normalized.document_format.value,
            extractor_name=normalized.extractor.name,
            extractor_version=normalized.extractor.version,
            chunker_version=chunked.chunker_version,
            provenance_version=PERSISTENT_PROVENANCE_VERSION,
            embedding_status=embedding_status,
            embedded_chunk_count=len(embedding_rows),
            embedding_error=embedding_error,
            updated_at=document.updated_at,
        )
    except DocumentOwnershipLostError:
        session.rollback()
        raise
    except DocumentBusyError:
        session.rollback()
        raise
    except DocumentNotFoundError:
        session.rollback()
        raise
    except Exception as exc:
        session.rollback()
        # Preserve previously committed blocks/chunks/FTS by rolling back Tx B only.
        _mark_document_failed(document_id, attempt_id, _safe_error_message(exc))
        if isinstance(exc, DocumentStoredFileError):
            raise
        logger.exception(
            "Document processing failed (document_id=%s, attempt_id=%s)",
            document_id,
            attempt_id,
        )
        raise DocumentProcessingError(_safe_error_message(exc)) from exc
    finally:
        heartbeat.stop()
