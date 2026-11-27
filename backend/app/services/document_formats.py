"""Upload formats accepted end to end, and their cheap pre-parse checks.

Only formats with a registered extractor, persistence and retrieval support are
listed here. The format is chosen from the upload's file extension and then
confirmed by content: a signature check here and a full extraction during
ingestion, so a renamed or malformed file is rejected at upload time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from app.services.extraction.model import DocumentFormat


@dataclass(frozen=True, slots=True)
class UploadFormat:
    document_format: DocumentFormat
    extension: str
    label: str
    mime_type: str


SUPPORTED_UPLOAD_FORMATS: tuple[UploadFormat, ...] = (
    UploadFormat(DocumentFormat.PDF, "pdf", "PDF", "application/pdf"),
    UploadFormat(
        DocumentFormat.DOCX,
        "docx",
        "Word (DOCX)",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
    UploadFormat(
        DocumentFormat.XLSX,
        "xlsx",
        "Excel (XLSX)",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
    UploadFormat(DocumentFormat.CSV, "csv", "CSV", "text/csv"),
    UploadFormat(DocumentFormat.TXT, "txt", "Plain text (UTF-8)", "text/plain"),
)

_BY_EXTENSION = {item.extension: item for item in SUPPORTED_UPLOAD_FORMATS}
_BY_FORMAT = {item.document_format: item for item in SUPPORTED_UPLOAD_FORMATS}

PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"


def detect_upload_format(filename: str | None) -> UploadFormat | None:
    """Format for a client-supplied filename by extension, or ``None``."""
    if not filename:
        return None
    suffix = PurePath(filename).suffix.lower().lstrip(".")
    return _BY_EXTENSION.get(suffix)


def upload_format_for(document_format: DocumentFormat) -> UploadFormat:
    return _BY_FORMAT[document_format]


def signature_problem(upload_format: UploadFormat, data: bytes) -> str | None:
    """A user-facing reason the bytes cannot be this format, or ``None``."""
    fmt = upload_format.document_format
    if not data:
        return "The uploaded file is empty."
    if fmt is DocumentFormat.PDF:
        return None if PDF_MAGIC in data[:1024] else "The uploaded file is not a valid PDF."
    if fmt in (DocumentFormat.DOCX, DocumentFormat.XLSX):
        return (
            None
            if data.startswith(ZIP_MAGIC)
            else f"The uploaded file is not a valid {upload_format.label} file."
        )
    if b"\x00" in data[:8192] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return f"The uploaded file is not {upload_format.label} text."
    return None


def accepted_extensions() -> list[str]:
    return [f".{item.extension}" for item in SUPPORTED_UPLOAD_FORMATS]
