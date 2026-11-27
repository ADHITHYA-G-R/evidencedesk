"""Persist uploaded documents and register document metadata.

Every upload is fully extracted once before it is stored, so corrupt,
mislabelled, protected or over-limit files are rejected at upload time with a
specific reason instead of failing later during processing.
"""

from __future__ import annotations

import logging
import uuid

from sqlalchemy.orm import Session

from app.db.models.document import Document, DocumentStatus
from app.services.document_formats import UploadFormat, upload_format_for
from app.services.extraction.model import DocumentFormat
from app.services.extraction.registry import create_default_registry
from app.services.pdf_extraction import extract_text_from_pdf
from app.services.storage import delete_stored_file, store_document

logger = logging.getLogger(__name__)


def _delete_new_stored_file(*, document_id: str, storage_path: str) -> None:
    """Best-effort cleanup of a file that has no committed DB row yet."""
    try:
        delete_stored_file(storage_path)
    except Exception:
        logger.exception(
            "Failed to delete stored PDF after database registration failure "
            "(document_id=%s, storage_path=%s)",
            document_id,
            storage_path,
        )


def validate_document_bytes(upload_format: UploadFormat, data: bytes) -> int | None:
    """Extract ``data`` once to prove it is readable; returns the PDF page count.

    Raises the PDF-specific errors for PDFs (unchanged behaviour) and
    ``DocumentExtractionError`` subclasses for other formats.
    """
    if upload_format.document_format is DocumentFormat.PDF:
        return extract_text_from_pdf(data).total_pages
    create_default_registry().extract(upload_format.document_format, data)
    return None


def ingest_uploaded_document(
    database: Session,
    *,
    data: bytes,
    filename: str,
    upload_format: UploadFormat,
    owner_user_id: str | None = None,
    department: str | None = None,
    access_level: str = "restricted",
) -> Document:
    """Validate, store a document on disk and create a matching Document row.

    If the database commit fails after the file has been written, the newly
    stored file is deleted so the filesystem is not left with an orphan.
    """
    total_pages = validate_document_bytes(upload_format, data)
    document_id = str(uuid.uuid4())
    stored = store_document(data, document_id, upload_format.extension)

    document = Document(
        id=document_id,
        filename=filename,
        storage_path=stored.storage_path,
        sha256=stored.sha256,
        file_size_bytes=stored.file_size_bytes,
        total_pages=total_pages,
        status=DocumentStatus.UPLOADED,
        document_format=upload_format.document_format.value,
        mime_type=upload_format.mime_type,
        owner_user_id=owner_user_id,
        department=department,
        access_level=access_level,
    )

    try:
        database.add(document)
        database.commit()
    except Exception:
        logger.exception(
            "Database registration failed after storing PDF "
            "(document_id=%s, storage_path=%s)",
            document_id,
            stored.storage_path,
        )
        database.rollback()
        _delete_new_stored_file(
            document_id=document_id,
            storage_path=stored.storage_path,
        )
        raise

    try:
        database.refresh(document)
    except Exception:
        # Commit already succeeded; never delete the file in this path or the
        # database row would point at a missing object.
        logger.exception(
            "Document row committed but session refresh failed "
            "(document_id=%s, storage_path=%s)",
            document_id,
            stored.storage_path,
        )
        raise

    return document


def ingest_uploaded_pdf(
    database: Session,
    *,
    pdf_bytes: bytes,
    filename: str,
    owner_user_id: str | None = None,
    department: str | None = None,
    access_level: str = "restricted",
) -> Document:
    """Store a PDF on disk and create a matching Document row."""
    return ingest_uploaded_document(
        database,
        data=pdf_bytes,
        filename=filename,
        upload_format=upload_format_for(DocumentFormat.PDF),
        owner_user_id=owner_user_id,
        department=department,
        access_level=access_level,
    )
