"""Persisted dense embedding vectors keyed by model identity and signature."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.db.models.chunk import DocumentChunk
    from app.db.models.document import Document


class ChunkEmbedding(Base):
    """Persisted float32 vector for a single ``DocumentChunk`` under one model."""

    __tablename__ = "chunk_embeddings"
    __table_args__ = (
        UniqueConstraint(
            "chunk_id",
            "provider",
            "model_name",
            "model_version",
            "dimensions",
            name="uq_chunk_embeddings_chunk_model",
        ),
        CheckConstraint("dimensions >= 1", name="ck_chunk_embeddings_dimensions"),
        CheckConstraint("l2_norm > 0.0", name="ck_chunk_embeddings_l2_norm"),
        Index(
            "ix_chunk_embeddings_lookup",
            "provider",
            "model_name",
            "model_version",
            "dimensions",
            "document_id",
        ),
        Index("ix_chunk_embeddings_document_id", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    chunk_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("document_chunks.id", ondelete="CASCADE"),
        nullable=False,
    )
    document_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    dimensions: Mapped[int] = mapped_column(Integer, nullable=False)
    processing_signature: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_blob: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    l2_norm: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    chunk: Mapped[DocumentChunk] = relationship("DocumentChunk", back_populates="embeddings")
    document: Mapped[Document] = relationship("Document", back_populates="embeddings")
