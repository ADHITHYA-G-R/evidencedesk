"""Document management, ingestion, processing, evidence and embedding endpoints.

Every route requires an authenticated principal. Documents the principal may
not access are reported as not found.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import document_not_found, get_current_principal, require_document_access
from app.core.config import settings
from app.db.models.document import Document, DocumentStatus
from app.db.models.embedding import ChunkEmbedding
from app.db.models.user import User
from app.db.session import get_db
from app.schemas.documents import (
    BatchDocumentUploadResponse,
    BatchUploadFailureItem,
    DocumentAccessUpdateRequest,
    DocumentDeleteResponse,
    DocumentEmbedResponse,
    DocumentEvidenceResponse,
    DocumentExtractionResponse,
    DocumentListResponse,
    DocumentProcessResponse,
    DocumentStatusResponse,
    DocumentSummaryResponse,
    DocumentUploadResponse,
    EvidenceBlockResponse,
    EvidenceChunkResponse,
    PageExtractionResponse,
    SupportedFormatResponse,
)
from app.services.access import (
    ACCESS_LEVELS,
    Principal,
    accessible_documents_clause,
    can_manage_document,
    default_access_for_upload,
)
from app.services.document_formats import (
    SUPPORTED_UPLOAD_FORMATS,
    UploadFormat,
    accepted_extensions,
    detect_upload_format,
    signature_problem,
)
from app.services.document_ingestion import ingest_uploaded_document
from app.services.document_management import (
    DocumentConflictError,
    DocumentStats,
    delete_document_and_file,
    describe_locator_json,
    get_document_evidence,
    get_document_stats,
    list_documents_with_stats,
    parse_block_metadata,
    parse_chunk_metadata,
)
from app.services.document_processing import (
    DocumentBusyError,
    DocumentNotFoundError,
    DocumentOwnershipLostError,
    DocumentProcessingError,
    DocumentStoredFileError,
    process_document,
)
from app.services.embeddings import (
    EmbeddingCredentialsError,
    EmbeddingDimensionMismatchError,
    EmbeddingGenerationError,
    EmbeddingUnavailableError,
    build_embedding_provider,
)
from app.services.extraction.errors import (
    DocumentExtractionError,
    PasswordProtectedDocumentError,
)
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)
from app.services.retrieval.semantic import persist_document_embeddings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

PDF_EXTENSION = ".pdf"
MAX_BATCH_FILES = 25


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload while enforcing a hard byte limit."""
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Uploaded file exceeds the maximum allowed size of "
                f"{max_bytes} bytes."
            ),
        )
    return data


def _validate_pdf_filename(filename: str | None) -> str:
    """Ensure a filename is present and uses a .pdf extension (extract endpoint)."""
    if filename is None or not filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required for the uploaded PDF.",
        )
    normalized = filename.strip()
    if not normalized.lower().endswith(PDF_EXTENSION):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted. The filename must end with .pdf.",
        )
    return normalized


def _resolve_upload(filename: str | None) -> tuple[str, UploadFormat]:
    if filename is None or not filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required for the uploaded document.",
        )
    normalized = filename.strip()
    upload_format = detect_upload_format(normalized)
    if upload_format is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Unsupported file type. Supported formats: "
                f"{', '.join(accepted_extensions())}."
            ),
        )
    return normalized, upload_format


def _check_signature(upload_format: UploadFormat, data: bytes) -> None:
    problem = signature_problem(upload_format, data)
    if problem is not None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=problem)


def _extraction_error_detail(exc: Exception, upload_format: UploadFormat) -> str:
    if isinstance(exc, (PasswordProtectedPdfError, InvalidPdfError)):
        return str(exc)
    if isinstance(exc, PasswordProtectedDocumentError):
        return str(exc)
    if isinstance(exc, DocumentExtractionError):
        return str(exc) or f"Unable to read the uploaded {upload_format.label} file."
    return f"Unable to read the uploaded {upload_format.label} file."


def _resolve_access(
    principal: Principal,
    access_level: str | None,
    department: str | None,
) -> tuple[str, str | None]:
    default_level, default_department = default_access_for_upload(principal)
    level = (access_level or default_level).strip().lower()
    if level not in ACCESS_LEVELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"access_level must be one of: {', '.join(ACCESS_LEVELS)}.",
        )
    dept = (department or "").strip() or default_department or (principal.department or None)
    if level == "department":
        if not dept:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="A department is required for department-level access.",
            )
        if not principal.is_admin and (dept or "").lower() != (principal.department or "").strip().lower():
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Analysts can only assign documents to their own department.",
            )
    return level, dept


def _owner_names(database: Session, documents: list[Document]) -> dict[str, str]:
    owner_ids = {doc.owner_user_id for doc in documents if doc.owner_user_id}
    if not owner_ids:
        return {}
    rows = database.execute(select(User.id, User.username).where(User.id.in_(owner_ids))).all()
    return {row[0]: row[1] for row in rows}


def _to_summary_response(
    document: Document,
    stats: DocumentStats,
    *,
    principal: Principal | None = None,
    owner_names: dict[str, str] | None = None,
) -> DocumentSummaryResponse:
    return DocumentSummaryResponse(
        id=document.id,
        filename=document.filename,
        sha256=document.sha256,
        file_size_bytes=document.file_size_bytes,
        total_pages=document.total_pages,
        total_blocks=document.total_blocks,
        status=document.status,
        provenance_status=document.provenance_status,
        requires_reprocessing=document.requires_reprocessing,
        document_format=document.document_format,
        mime_type=document.mime_type,
        extractor_name=document.extractor_name,
        extractor_version=document.extractor_version,
        chunker_version=document.chunker_version,
        provenance_version=document.provenance_version,
        block_count=stats.block_count,
        chunk_count=stats.chunk_count,
        embedding_count=stats.embedding_count,
        processing_error=document.processing_error,
        access_level=document.access_level or "restricted",
        department=document.department,
        owner_user_id=document.owner_user_id,
        owner_username=(owner_names or {}).get(document.owner_user_id or ""),
        can_manage=principal is not None and can_manage_document(principal, document),
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


@router.get(
    "/formats",
    response_model=list[SupportedFormatResponse],
)
def list_supported_formats(
    principal: Principal = Depends(get_current_principal),
) -> list[SupportedFormatResponse]:
    """Formats accepted end to end (upload, extraction, chunking, retrieval)."""
    return [
        SupportedFormatResponse(extension=f".{item.extension}", label=item.label, mime_type=item.mime_type)
        for item in SUPPORTED_UPLOAD_FORMATS
    ]


async def _ingest_one(
    database: Session,
    principal: Principal,
    upload: UploadFile,
    *,
    access_level: str,
    department: str | None,
) -> Document:
    filename, upload_format = _resolve_upload(upload.filename)
    data = await _read_upload_limited(upload, settings.max_upload_bytes)
    _check_signature(upload_format, data)
    try:
        return ingest_uploaded_document(
            database,
            data=data,
            filename=filename,
            upload_format=upload_format,
            owner_user_id=principal.user_id,
            department=department,
            access_level=access_level,
        )
    except (PasswordProtectedPdfError, InvalidPdfError, DocumentExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_extraction_error_detail(exc, upload_format),
        ) from None
    except FileExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A stored file already exists for the generated document ID.",
        ) from None
    except MemoryError:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="The uploaded file is too complex to process within resource limits.",
        ) from None
    except Exception:
        logger.exception("Unhandled failure while persisting uploaded document")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to persist the uploaded document.",
        ) from None


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(..., description="Document to persist (PDF, DOCX, XLSX, CSV or TXT)."),
    access_level: str | None = Form(default=None),
    department: str | None = Form(default=None),
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentUploadResponse:
    """Validate, store, and register one uploaded document (legacy single-file contract)."""
    level, dept = _resolve_access(principal, access_level, department)
    document = await _ingest_one(database, principal, file, access_level=level, department=dept)
    return DocumentUploadResponse(
        id=document.id,
        filename=document.filename,
        storage_path=document.storage_path,
        sha256=document.sha256,
        file_size_bytes=document.file_size_bytes,
        total_pages=document.total_pages,
        status=document.status,
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


@router.post(
    "/batch",
    response_model=BatchDocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents_batch(
    files: list[UploadFile] = File(
        ...,
        description="One or more documents (PDF, DOCX, XLSX, CSV, TXT) to validate and persist.",
    ),
    access_level: str | None = Form(default=None),
    department: str | None = Form(default=None),
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> BatchDocumentUploadResponse:
    """Validate and register multiple uploaded documents without exposing file paths."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be provided.",
        )
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Batch upload supports at most {MAX_BATCH_FILES} files per request.",
        )
    level, dept = _resolve_access(principal, access_level, department)

    uploaded: list[DocumentSummaryResponse] = []
    failed: list[BatchUploadFailureItem] = []
    owner_names = {principal.user_id: principal.username} if principal.user_id else {}

    for item in files:
        raw_name = item.filename or "<unnamed>"
        try:
            document = await _ingest_one(database, principal, item, access_level=level, department=dept)
            uploaded.append(
                _to_summary_response(
                    document,
                    DocumentStats(block_count=0, chunk_count=0, embedding_count=0),
                    principal=principal,
                    owner_names=owner_names,
                )
            )
        except HTTPException as exc:
            failed.append(BatchUploadFailureItem(filename=raw_name, detail=str(exc.detail)))

    if not uploaded and failed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"All files in batch upload failed validation: {failed[0].detail}",
        )

    return BatchDocumentUploadResponse(uploaded=uploaded, failed=failed)


@router.post(
    "/extract",
    response_model=DocumentExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_document(
    file: UploadFile = File(..., description="PDF document to extract text from."),
    principal: Principal = Depends(get_current_principal),
) -> DocumentExtractionResponse:
    """Extract text from an uploaded PDF without persisting the file."""
    filename = _validate_pdf_filename(file.filename)
    pdf_bytes = await _read_upload_limited(file, settings.max_upload_bytes)
    if not pdf_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded file is empty.")
    if b"%PDF" not in pdf_bytes[:1024]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded file is not a valid PDF."
        )

    try:
        result = extract_text_from_pdf(pdf_bytes)
    except (PasswordProtectedPdfError, InvalidPdfError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to extract text from the uploaded PDF.",
        ) from None

    return DocumentExtractionResponse(
        filename=filename,
        total_pages=result.total_pages,
        pages=[
            PageExtractionResponse(
                page_number=page.page_number,
                text=page.text,
                has_text=page.has_text,
            )
            for page in result.pages
        ],
    )


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
)
def list_documents(
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentListResponse:
    """List documents the caller may access, with processing and indexing metadata."""
    rows = list_documents_with_stats(
        database,
        status_filter=status_filter,
        access_clause=accessible_documents_clause(principal),
    )
    owner_names = _owner_names(database, [doc for doc, _ in rows])
    summaries = [
        _to_summary_response(doc, stats, principal=principal, owner_names=owner_names)
        for doc, stats in rows
    ]
    return DocumentListResponse(total=len(summaries), documents=summaries)


@router.get(
    "/{document_id}",
    response_model=DocumentSummaryResponse,
    status_code=status.HTTP_200_OK,
)
def get_document_metadata(
    document_id: str,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentSummaryResponse:
    """Retrieve metadata for a single document without exposing internal paths."""
    document = require_document_access(database, principal, document_id)
    stats = get_document_stats(database, document_id)
    return _to_summary_response(
        document, stats, principal=principal, owner_names=_owner_names(database, [document])
    )


@router.patch(
    "/{document_id}/access",
    response_model=DocumentSummaryResponse,
)
def update_document_access(
    document_id: str,
    payload: DocumentAccessUpdateRequest,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentSummaryResponse:
    """Reclassify a document's visibility (owner or administrator)."""
    document = require_document_access(database, principal, document_id)
    if not can_manage_document(principal, document):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner or an administrator can change access.",
        )
    level, dept = _resolve_access(principal, payload.access_level, payload.department)
    document.access_level = level
    document.department = dept
    database.commit()
    database.refresh(document)
    stats = get_document_stats(database, document_id)
    return _to_summary_response(
        document, stats, principal=principal, owner_names=_owner_names(database, [document])
    )


@router.get(
    "/{document_id}/status",
    response_model=DocumentStatusResponse,
    status_code=status.HTTP_200_OK,
)
def get_document_status(
    document_id: str,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentStatusResponse:
    """Return current processing, lease, provenance and indexing counts."""
    document = require_document_access(database, principal, document_id)
    stats = get_document_stats(database, document_id)
    return DocumentStatusResponse(
        document_id=document.id,
        filename=document.filename,
        status=document.status,
        provenance_status=document.provenance_status,
        requires_reprocessing=document.requires_reprocessing,
        processing_error=document.processing_error,
        processing_started_at=document.processing_started_at,
        processing_lease_expires_at=document.processing_lease_expires_at,
        total_pages=document.total_pages,
        total_blocks=document.total_blocks,
        block_count=stats.block_count,
        chunk_count=stats.chunk_count,
        embedding_count=stats.embedding_count,
        updated_at=document.updated_at,
    )


@router.get(
    "/{document_id}/evidence",
    response_model=DocumentEvidenceResponse,
    status_code=status.HTTP_200_OK,
)
def get_document_source_evidence(
    document_id: str,
    block_index: int | None = Query(default=None, ge=0),
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentEvidenceResponse:
    """Return extracted source blocks and provenance-verified chunks for navigation."""
    document = require_document_access(database, principal, document_id)

    blocks, verified_chunks = get_document_evidence(
        database,
        document=document,
        block_index=block_index,
    )
    block_responses: list[EvidenceBlockResponse] = []
    for block in blocks:
        locator_dict, section_dict = parse_block_metadata(block)
        block_responses.append(
            EvidenceBlockResponse(
                block_id=block.id,
                block_index=block.block_index,
                unit=block.unit,
                locator_schema_version=block.locator_schema_version,
                locator=locator_dict,
                section=section_dict,
                content_type=block.content_type,
                location_label=describe_locator_json(block.locator_json),
                has_text=block.has_text,
                text_sha256=block.text_sha256,
                text=block.text,
            )
        )

    chunk_responses: list[EvidenceChunkResponse] = []
    for chunk, verified in verified_chunks:
        locator_dict, section_dict = parse_chunk_metadata(chunk)
        chunk_responses.append(
            EvidenceChunkResponse(
                chunk_id=chunk.id,
                chunk_index=chunk.chunk_index,
                source_block_id=chunk.source_block_id,
                block_index=chunk.block_index,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                page_number=chunk.page_number,
                locator=locator_dict,
                location_label=describe_locator_json(chunk.locator_json),
                section=section_dict,
                content_type=chunk.content_type,
                token_count=chunk.token_count,
                text=chunk.text,
                provenance_verified=verified,
            )
        )

    return DocumentEvidenceResponse(
        document_id=document.id,
        filename=document.filename,
        status=document.status,
        provenance_status=document.provenance_status,
        requires_reprocessing=document.requires_reprocessing,
        document_format=document.document_format,
        sha256=document.sha256,
        blocks=block_responses,
        chunks=chunk_responses,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentProcessResponse,
    status_code=status.HTTP_200_OK,
)
def process_uploaded_document(
    document_id: str,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentProcessResponse:
    """Extract, chunk, verify provenance, index and optionally embed a document."""
    require_document_access(database, principal, document_id)
    database.rollback()
    try:
        result = process_document(database, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from None
    except (DocumentBusyError, DocumentOwnershipLostError, DocumentStoredFileError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from None
    except Exception:
        logger.exception(
            "Unhandled failure while processing document_id=%s",
            document_id,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document processing failed.",
        ) from None

    return DocumentProcessResponse(
        document_id=result.document_id,
        filename=result.filename,
        status=result.status,
        total_pages=result.total_pages,
        total_blocks=result.total_blocks,
        chunk_count=result.chunk_count,
        tokenizer_encoding=result.tokenizer_encoding,
        chunk_max_tokens=result.chunk_max_tokens,
        chunk_overlap_tokens=result.chunk_overlap_tokens,
        document_format=result.document_format,
        extractor_name=result.extractor_name,
        extractor_version=result.extractor_version,
        chunker_version=result.chunker_version,
        provenance_version=result.provenance_version,
        embedding_status=result.embedding_status,
        embedded_chunk_count=result.embedded_chunk_count,
        embedding_error=result.embedding_error,
        updated_at=result.updated_at,
    )


@router.post(
    "/{document_id}/embed",
    response_model=DocumentEmbedResponse,
    status_code=status.HTTP_200_OK,
)
def embed_processed_document(
    document_id: str,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentEmbedResponse:
    """Compute and persist vector embeddings for an already-processed document."""
    document = require_document_access(database, principal, document_id)
    if document.status != DocumentStatus.PROCESSED or document.requires_reprocessing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document must be processed with universal provenance before generating embeddings.",
        )

    try:
        provider = build_embedding_provider(settings)
    except EmbeddingUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from None
    except EmbeddingCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from None

    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Embedding provider is not configured (EMBEDDING_PROVIDER='none').",
        )

    try:
        count = persist_document_embeddings(
            database,
            document=document,
            provider=provider,
        )
    except EmbeddingCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from None
    except (EmbeddingUnavailableError, EmbeddingGenerationError, EmbeddingDimensionMismatchError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from None
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None

    identity = provider.identity
    dims = identity.dimensions or 1
    if count > 0 and identity.dimensions is None:
        stored_dim = database.scalar(
            select(ChunkEmbedding.dimensions)
            .where(
                ChunkEmbedding.document_id == document.id,
                ChunkEmbedding.provider == identity.provider,
                ChunkEmbedding.model_name == identity.model_name,
            )
            .limit(1)
        )
        if stored_dim is not None:
            dims = int(stored_dim)

    return DocumentEmbedResponse(
        document_id=document.id,
        provider=identity.provider,
        model_name=identity.model_name,
        model_version=identity.model_version,
        dimensions=dims,
        embedded_chunk_count=count,
    )


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
)
def delete_document(
    document_id: str,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> DocumentDeleteResponse:
    """Delete a document, its blocks, chunks, FTS entries, embeddings and stored file."""
    document = require_document_access(database, principal, document_id)
    if not can_manage_document(principal, document):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the document owner or an administrator can delete this document.",
        )
    try:
        deleted = delete_document_and_file(database, document_id=document_id)
    except DocumentConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None

    if not deleted:
        raise document_not_found(document_id)

    return DocumentDeleteResponse(document_id=document_id, deleted=True)
