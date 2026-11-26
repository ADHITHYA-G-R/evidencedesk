"""Persist uploaded PDFs and register document metadata."""

from __future__ import annotations

import logging
import uuid

from sqlalchemy.orm import Session

from app.db.models.document import Document, DocumentStatus
from app.services.pdf_extraction import extract_text_from_pdf
from app.services.storage import delete_stored_file, store_pdf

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


def ingest_uploaded_pdf(
    database: Session,
    *,
    pdf_bytes: bytes,
    filename: str,
) -> Document:
    """Store a PDF on disk and create a matching Document row.

    If the database commit fails after the file has been written, the newly
    stored PDF is deleted so the filesystem is not left with an orphan.
    """
    extraction = extract_text_from_pdf(pdf_bytes)
    document_id = str(uuid.uuid4())
    stored = store_pdf(pdf_bytes, document_id)

    document = Document(
        id=document_id,
        filename=filename,
        storage_path=stored.storage_path,
        sha256=stored.sha256,
        file_size_bytes=stored.file_size_bytes,
        total_pages=extraction.total_pages,
        status=DocumentStatus.UPLOADED,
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
