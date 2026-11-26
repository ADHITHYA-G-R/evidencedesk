"""Synchronous document extraction and chunk persistence."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, or_, update
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.session import SessionLocal
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)
from app.services.storage import (
    StoredFileMissingError,
    StoredFilePathError,
    read_stored_file,
)
from app.services.text_chunking import chunk_pages
from app.services.tokenization import get_default_tokenizer

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """Base domain error for document processing."""


class DocumentNotFoundError(DocumentProcessingError):
    """Raised when the requested document does not exist."""


class DocumentBusyError(DocumentProcessingError):
    """Raised when the document is already being processed under an active lease."""


class DocumentOwnershipLostError(DocumentProcessingError):
    """Raised when this attempt no longer owns the processing lease."""


class DocumentStoredFileError(DocumentProcessingError):
    """Raised when the document's stored PDF cannot be read."""


@dataclass(frozen=True, slots=True)
class DocumentProcessResult:
    """Metadata returned after successful processing."""

    document_id: str
    filename: str
    status: DocumentStatus
    total_pages: int | None
    chunk_count: int
    tokenizer_encoding: str
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    updated_at: object


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_error_message(exc: Exception) -> str:
    """Return a short client-safe failure message."""
    if isinstance(exc, PasswordProtectedPdfError):
        return "Password-protected PDFs are not supported."
    if isinstance(exc, InvalidPdfError):
        return "The stored file is not a valid PDF."
    if isinstance(exc, (StoredFileMissingError, StoredFilePathError)):
        return "The stored PDF file is missing or inaccessible."
    return "Document processing failed."


def _tx_b_after_delete_hook() -> None:
    """Test seam invoked after chunk deletion inside Tx B, before inserts."""
    return None


def renew_processing_lease(document_id: str, attempt_id: str) -> bool:
    """Extend the lease for ``attempt_id`` using a short independent transaction.

    Returns True when this attempt still owns the document and the lease was
    renewed. Commits immediately so no connection stays open during CPU work.
    """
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


def process_document(session: Session, document_id: str) -> DocumentProcessResult:
    """Extract, chunk, and persist chunks for an uploaded document."""
    attempt_id = str(uuid.uuid4())
    _claim_document(session, document_id, attempt_id)

    document = session.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    tokenizer_encoding = settings.tokenizer_encoding
    chunk_max_tokens = settings.chunk_max_tokens
    chunk_overlap_tokens = settings.chunk_overlap_tokens
    storage_path = document.storage_path
    filename = document.filename
    # End the post-claim read transaction so BEGIN IMMEDIATE does not hold a
    # reserved lock across PDF extraction / chunking (heartbeat needs writes).
    session.commit()

    heartbeat = _LeaseHeartbeat(document_id, attempt_id)
    heartbeat.start()
    try:
        try:
            pdf_bytes = read_stored_file(storage_path)
        except (StoredFileMissingError, StoredFilePathError) as exc:
            raise DocumentStoredFileError(str(exc)) from exc

        extraction = extract_text_from_pdf(pdf_bytes)
        tokenizer = get_default_tokenizer(tokenizer_encoding)
        text_chunks = chunk_pages(
            extraction.pages,
            filename,
            max_tokens=chunk_max_tokens,
            overlap_tokens=chunk_overlap_tokens,
            tokenizer=tokenizer,
        )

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

        # Tx B: replace chunks and mark PROCESSED only while we still own the token.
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
        _tx_b_after_delete_hook()

        for text_chunk in text_chunks:
            session.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=text_chunk.chunk_index,
                    page_number=text_chunk.page_number,
                    text=text_chunk.text,
                    token_count=text_chunk.token_count,
                )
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
                total_pages=extraction.total_pages,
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
            chunk_count=len(text_chunks),
            tokenizer_encoding=tokenizer_encoding,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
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
        # Preserve previously committed chunks by rolling back Tx B only.
        # Mark FAILED only while this attempt still owns the document.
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
