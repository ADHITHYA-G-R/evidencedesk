"""Document database model."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Enum as SQLAlchemyEnum
from sqlalchemy import Integer, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.block import DocumentBlock
    from app.db.models.chunk import DocumentChunk
    from app.db.models.embedding import ChunkEmbedding


class DocumentStatus(str, Enum):
    """Processing states for an uploaded document."""

    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class Document(Base):
    """Persistent metadata for an uploaded document."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
    )

    filename: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    storage_path: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    file_size_bytes: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    total_pages: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    total_blocks: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    status: Mapped[DocumentStatus] = mapped_column(
        SQLAlchemyEnum(
            DocumentStatus,
            values_callable=lambda enum: [item.value for item in enum],
        ),
        nullable=False,
        default=DocumentStatus.UPLOADED,
    )

    processing_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    document_format: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )

    mime_type: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    extractor_name: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    extractor_version: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    extractor_engine: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    extractor_engine_version: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    chunker_version: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
    )

    provenance_version: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )

    tokenizer_encoding: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    chunk_max_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    chunk_overlap_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    processing_attempt_id: Mapped[str | None] = mapped_column(
        String(36),
        nullable=True,
    )

    processing_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    processing_lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Access control (see app.services.access). Rows created before access
    # control existed have no owner and default to "restricted" (admins only).
    # No database foreign key: SQLite cannot add or drop one in place without
    # recreating the documents table (which would cascade-delete its chunks);
    # users are deactivated, never deleted.
    owner_user_id: Mapped[str | None] = mapped_column(
        String(36),
        nullable=True,
        index=True,
    )

    department: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
    )

    access_level: Mapped[str] = mapped_column(
        String(16),
        nullable=False,
        default="restricted",
        server_default="restricted",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    blocks: Mapped[list[DocumentBlock]] = relationship(
        "DocumentBlock",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    chunks: Mapped[list[DocumentChunk]] = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    embeddings: Mapped[list[ChunkEmbedding]] = relationship(
        "ChunkEmbedding",
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    @property
    def has_universal_provenance(self) -> bool:
        """True when processed with verified block/chunk/locator provenance."""
        return (
            self.provenance_version is not None
            and self.chunker_version is not None
            and self.extractor_name is not None
            and self.extractor_version is not None
        )

    @property
    def requires_reprocessing(self) -> bool:
        """True for legacy processed documents lacking universal provenance."""
        return self.status == DocumentStatus.PROCESSED and not self.has_universal_provenance

    @property
    def provenance_status(self) -> str:
        if self.status == DocumentStatus.PROCESSED:
            return (
                "verified"
                if self.has_universal_provenance
                else "legacy_reprocessing_required"
            )
        if self.status == DocumentStatus.UPLOADED:
            return "pending"
        if self.status == DocumentStatus.PROCESSING:
            return "processing"
        return "failed"

    def processing_signature(self) -> str | None:
        """Stable processing configuration signature for embedding compatibility."""
        if not self.has_universal_provenance:
            return None
        return "|".join(
            [
                str(self.extractor_name),
                str(self.extractor_version),
                str(self.chunker_version),
                str(self.tokenizer_encoding),
                str(self.chunk_max_tokens),
                str(self.chunk_overlap_tokens),
                str(self.provenance_version),
            ]
        )
