"""Document ingestion and extraction endpoints."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas.documents import DocumentExtractionResponse, PageExtractionResponse
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)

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
    except PasswordProtectedPdfError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None
    except InvalidPdfError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None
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
