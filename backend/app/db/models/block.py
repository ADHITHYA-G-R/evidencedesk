"""Immutable extracted source-block database model."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.chunk import DocumentChunk
    from app.db.models.document import Document


class DocumentBlock(Base):
    """Persisted verbatim extracted source block for independent verification."""

    __tablename__ = "document_blocks"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "block_index",
            name="uq_document_blocks_document_id_block_index",
        ),
        CheckConstraint("block_index >= 0", name="ck_document_blocks_block_index"),
        CheckConstraint(
            "locator_schema_version >= 1",
            name="ck_document_blocks_locator_schema_version",
        ),
        Index("ix_document_blocks_document_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    block_index: Mapped[int] = mapped_column(Integer, nullable=False)
    unit: Mapped[str] = mapped_column(String(64), nullable=False)
    locator_schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    locator_kind: Mapped[str] = mapped_column(String(128), nullable=False)
    locator_json: Mapped[str] = mapped_column(Text, nullable=False)
    section_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_type: Mapped[str] = mapped_column(String(32), nullable=False)
    has_text: Mapped[bool] = mapped_column(Boolean, nullable=False)
    text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    document: Mapped[Document] = relationship(
        "Document",
        back_populates="blocks",
    )
    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="source_block",
    )
