"""Document ingestion and extraction endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.session import get_db
from app.schemas.documents import (
    DocumentExtractionResponse,
    DocumentProcessResponse,
    DocumentUploadResponse,
    PageExtractionResponse,
)
from app.services.document_ingestion import ingest_uploaded_pdf
from app.services.document_processing import (
    DocumentBusyError,
    DocumentNotFoundError,
    DocumentOwnershipLostError,
    DocumentProcessingError,
    DocumentStoredFileError,
    process_document,
)
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

PDF_EXTENSION = ".pdf"
PDF_MAGIC = b"%PDF"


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
    """Ensure a filename is present and uses a .pdf extension."""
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


def _validate_pdf_content(pdf_bytes: bytes) -> None:
    """Reject empty payloads and files that do not look like PDFs."""
    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    if PDF_MAGIC not in pdf_bytes[:1024]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is not a valid PDF.",
        )


def _map_extraction_error(exc: Exception) -> HTTPException:
    """Convert extraction failures into controlled client errors."""
    if isinstance(exc, PasswordProtectedPdfError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    if isinstance(exc, InvalidPdfError):
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unable to extract text from the uploaded PDF.",
    )


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(..., description="PDF document to persist."),
    database: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Validate, store, and register an uploaded PDF document."""
    filename = _validate_pdf_filename(file.filename)
    pdf_bytes = await _read_upload_limited(file, settings.max_upload_bytes)
    _validate_pdf_content(pdf_bytes)

    try:
        document = ingest_uploaded_pdf(
            database,
            pdf_bytes=pdf_bytes,
            filename=filename,
        )
    except (PasswordProtectedPdfError, InvalidPdfError) as exc:
        raise _map_extraction_error(exc) from None
    except FileExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A stored file already exists for the generated document ID.",
        ) from None
    except Exception:
        logger.exception("Unhandled failure while persisting uploaded document")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to persist the uploaded document.",
        ) from None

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
    "/{document_id}/process",
    response_model=DocumentProcessResponse,
    status_code=status.HTTP_200_OK,
)
def process_uploaded_document(
    document_id: str,
    database: Session = Depends(get_db),
) -> DocumentProcessResponse:
    """Extract and persist chunks for a previously uploaded PDF."""
    try:
        result = process_document(database, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from None
    except DocumentBusyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None
    except DocumentOwnershipLostError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from None
    except DocumentStoredFileError as exc:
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
        chunk_count=result.chunk_count,
        tokenizer_encoding=result.tokenizer_encoding,
        chunk_max_tokens=result.chunk_max_tokens,
        chunk_overlap_tokens=result.chunk_overlap_tokens,
        updated_at=result.updated_at,
    )


@router.post(
    "/extract",
    response_model=DocumentExtractionResponse,
    status_code=status.HTTP_200_OK,
)
async def extract_document(
    file: UploadFile = File(..., description="PDF document to extract text from."),
) -> DocumentExtractionResponse:
    """Extract text from an uploaded PDF without persisting the file."""
    filename = _validate_pdf_filename(file.filename)
    pdf_bytes = await _read_upload_limited(file, settings.max_upload_bytes)
    _validate_pdf_content(pdf_bytes)

    try:
        result = extract_text_from_pdf(pdf_bytes)
    except (PasswordProtectedPdfError, InvalidPdfError) as exc:
        raise _map_extraction_error(exc) from None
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
