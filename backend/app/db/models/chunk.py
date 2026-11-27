"""Document chunk database model with universal provenance and SQLite FTS5 sync."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    DDL,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.fts import CREATE_FTS_DDL_STATEMENTS, DROP_FTS_OBJECTS_SQL

if TYPE_CHECKING:
    from app.db.models.block import DocumentBlock
    from app.db.models.document import Document
    from app.db.models.embedding import ChunkEmbedding


class DocumentChunk(Base):
    """Persisted text chunk produced by document processing."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
        CheckConstraint("chunk_index >= 0", name="ck_document_chunks_chunk_index"),
        CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="ck_document_chunks_page_number",
        ),
        CheckConstraint("token_count >= 0", name="ck_document_chunks_token_count"),
        CheckConstraint(
            "block_index IS NULL OR block_index >= 0",
            name="ck_document_chunks_block_index",
        ),
        CheckConstraint(
            "char_start IS NULL OR (char_start >= 0 AND char_end > char_start)",
            name="ck_document_chunks_char_offsets",
        ),
        CheckConstraint(
            "locator_schema_version IS NULL OR locator_schema_version >= 1",
            name="ck_document_chunks_locator_schema_version",
        ),
        CheckConstraint(
            "("
            "block_index IS NULL AND char_start IS NULL AND char_end IS NULL "
            "AND locator_schema_version IS NULL AND locator_kind IS NULL "
            "AND locator_json IS NULL AND content_type IS NULL"
            ") OR ("
            "block_index IS NOT NULL AND char_start IS NOT NULL AND char_end IS NOT NULL "
            "AND locator_schema_version IS NOT NULL AND locator_kind IS NOT NULL "
            "AND locator_json IS NOT NULL AND content_type IS NOT NULL"
            ")",
            name="ck_document_chunks_provenance_complete",
        ),
        Index("ix_document_chunks_document_id", "document_id"),
        Index(
            "ix_document_chunks_document_id_page_number",
            "document_id",
            "page_number",
        ),
        Index(
            "ix_document_chunks_document_id_block_index",
            "document_id",
            "block_index",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )

    source_block_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("document_blocks.id", ondelete="SET NULL"),
        nullable=True,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    # Retained nullable for legacy compatibility and page-aware PDF fast filtering.
    page_number: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    block_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    locator_schema_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    locator_kind: Mapped[str | None] = mapped_column(String(128), nullable=True)
    locator_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    section_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(32), nullable=True)

    text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    token_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="chunks",
    )
    source_block: Mapped[DocumentBlock | None] = relationship(
        "DocumentBlock",
        back_populates="chunks",
    )
    embeddings: Mapped[list[ChunkEmbedding]] = relationship(
        "ChunkEmbedding",
        back_populates="chunk",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


for _stmt in CREATE_FTS_DDL_STATEMENTS:
    event.listen(
        DocumentChunk.__table__,
        "after_create",
        DDL(_stmt).execute_if(dialect="sqlite"),
    )

for _stmt in DROP_FTS_OBJECTS_SQL:
    event.listen(
        DocumentChunk.__table__,
        "before_drop",
        DDL(_stmt).execute_if(dialect="sqlite"),
    )
