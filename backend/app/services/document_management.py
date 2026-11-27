"""Document metadata listing, evidence inspection and safe deletion services."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from app.db.models.block import DocumentBlock
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.models.embedding import ChunkEmbedding
from app.services.extraction import deserialize_section, deserialize_versioned_locator
from app.services.storage import delete_stored_file

logger = logging.getLogger(__name__)


class DocumentConflictError(Exception):
    """Raised when a document operation conflicts with an active processing lease."""


@dataclass(frozen=True, slots=True)
class DocumentStats:
    block_count: int
    chunk_count: int
    embedding_count: int


def get_document_or_none(session: Session, document_id: str) -> Document | None:
    return session.get(Document, document_id)


def list_documents_with_stats(
    session: Session,
    *,
    status_filter: DocumentStatus | None = None,
    access_clause: ColumnElement[bool] | None = None,
) -> list[tuple[Document, DocumentStats]]:
    stmt = select(Document).order_by(Document.created_at.desc(), Document.id.asc())
    if status_filter is not None:
        stmt = stmt.where(Document.status == status_filter)
    if access_clause is not None:
        stmt = stmt.where(access_clause)
    documents = list(session.scalars(stmt).all())
    if not documents:
        return []

    doc_ids = [doc.id for doc in documents]
    block_counts = dict(
        session.execute(
            select(DocumentBlock.document_id, func.count(DocumentBlock.id))
            .where(DocumentBlock.document_id.in_(doc_ids))
            .group_by(DocumentBlock.document_id)
        ).all()
    )
    chunk_counts = dict(
        session.execute(
            select(DocumentChunk.document_id, func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id.in_(doc_ids))
            .group_by(DocumentChunk.document_id)
        ).all()
    )
    emb_counts = dict(
        session.execute(
            select(ChunkEmbedding.document_id, func.count(ChunkEmbedding.id))
            .where(ChunkEmbedding.document_id.in_(doc_ids))
            .group_by(ChunkEmbedding.document_id)
        ).all()
    )

    return [
        (
            doc,
            DocumentStats(
                block_count=int(block_counts.get(doc.id, 0)),
                chunk_count=int(chunk_counts.get(doc.id, 0)),
                embedding_count=int(emb_counts.get(doc.id, 0)),
            ),
        )
        for doc in documents
    ]


def get_document_stats(session: Session, document_id: str) -> DocumentStats:
    block_count = int(
        session.scalar(
            select(func.count(DocumentBlock.id)).where(
                DocumentBlock.document_id == document_id
            )
        )
        or 0
    )
    chunk_count = int(
        session.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.document_id == document_id
            )
        )
        or 0
    )
    emb_count = int(
        session.scalar(
            select(func.count(ChunkEmbedding.id)).where(
                ChunkEmbedding.document_id == document_id
            )
        )
        or 0
    )
    return DocumentStats(
        block_count=block_count,
        chunk_count=chunk_count,
        embedding_count=emb_count,
    )


def get_document_evidence(
    session: Session,
    *,
    document: Document,
    block_index: int | None = None,
) -> tuple[list[DocumentBlock], list[tuple[DocumentChunk, bool]]]:
    """Return ordered blocks and chunks with independent source-slice verification."""
    block_stmt = (
        select(DocumentBlock)
        .where(DocumentBlock.document_id == document.id)
        .order_by(DocumentBlock.block_index)
    )
    chunk_stmt = (
        select(DocumentChunk)
        .where(DocumentChunk.document_id == document.id)
        .order_by(DocumentChunk.chunk_index)
    )
    if block_index is not None:
        block_stmt = block_stmt.where(DocumentBlock.block_index == block_index)
        chunk_stmt = chunk_stmt.where(DocumentChunk.block_index == block_index)

    blocks = list(session.scalars(block_stmt).all())
    chunks = list(session.scalars(chunk_stmt).all())
    blocks_by_index = {b.block_index: b for b in blocks}

    verified_chunks: list[tuple[DocumentChunk, bool]] = []
    for chunk in chunks:
        verified = False
        if (
            chunk.block_index is not None
            and chunk.char_start is not None
            and chunk.char_end is not None
        ):
            block = blocks_by_index.get(chunk.block_index)
            if block is not None:
                sha_ok = (
                    hashlib.sha256(block.text.encode("utf-8")).hexdigest()
                    == block.text_sha256
                )
                verified = (
                    sha_ok
                    and 0 <= chunk.char_start < chunk.char_end <= len(block.text)
                    and block.text[chunk.char_start : chunk.char_end] == chunk.text
                )
        verified_chunks.append((chunk, verified))

    return blocks, verified_chunks


def parse_block_metadata(block: DocumentBlock) -> tuple[dict, dict | None]:
    locator = deserialize_versioned_locator(block.locator_json).to_dict()
    section = deserialize_section(block.section_json)
    return locator, (None if section is None else section.to_dict())


def describe_locator_json(raw: str | None) -> str | None:
    """Human-readable location ("page 3", "sheet 'Q3', rows 2–21") for a stored locator."""
    if raw is None:
        return None
    try:
        return deserialize_versioned_locator(raw).describe()
    except Exception:  # noqa: BLE001 - unreadable legacy locator: no label
        return None


def parse_chunk_metadata(chunk: DocumentChunk) -> tuple[dict | None, dict | None]:
    locator = (
        deserialize_versioned_locator(chunk.locator_json).to_dict()
        if chunk.locator_json is not None
        else None
    )
    section = deserialize_section(chunk.section_json)
    return locator, (None if section is None else section.to_dict())


def delete_document_and_file(session: Session, *, document_id: str) -> bool:
    """Delete a document and its indexed artifacts atomically, then remove stored file.

    Returns ``False`` if the document does not exist. Raises
    ``DocumentConflictError`` if an unexpired processing lease is active.
    """
    document = session.get(Document, document_id)
    if document is None:
        return False

    now = datetime.now(timezone.utc)
    if document.status == DocumentStatus.PROCESSING:
        expires = document.processing_lease_expires_at
        if expires is None or (
            expires.replace(tzinfo=timezone.utc) if expires.tzinfo is None else expires
        ) > now:
            raise DocumentConflictError(
                f"Document '{document_id}' is currently being processed and cannot be deleted."
            )

    storage_path = document.storage_path
    session.delete(document)
    session.commit()

    try:
        delete_stored_file(storage_path)
    except Exception:
        logger.exception(
            "Failed to delete stored file after document deletion (document_id=%s)",
            document_id,
        )
    return True
