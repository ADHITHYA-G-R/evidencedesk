"""Add chunker config columns and document_chunks table.

Revision ID: 0002_chunks
Revises: 0001_baseline
Create Date: 2026-11-25
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_chunks"
down_revision: Union[str, Sequence[str], None] = "0001_baseline"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    document_columns = {
        column["name"] for column in inspector.get_columns("documents")
    }

    with op.batch_alter_table("documents") as batch_op:
        if "tokenizer_encoding" not in document_columns:
            batch_op.add_column(
                sa.Column("tokenizer_encoding", sa.String(length=64), nullable=True)
            )
        if "chunk_max_tokens" not in document_columns:
            batch_op.add_column(
                sa.Column("chunk_max_tokens", sa.Integer(), nullable=True)
            )
        if "chunk_overlap_tokens" not in document_columns:
            batch_op.add_column(
                sa.Column("chunk_overlap_tokens", sa.Integer(), nullable=True)
            )

    if "document_chunks" in inspector.get_table_names():
        return

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "chunk_index >= 0",
            name="ck_document_chunks_chunk_index",
        ),
        sa.CheckConstraint(
            "page_number >= 1",
            name="ck_document_chunks_page_number",
        ),
        sa.CheckConstraint(
            "token_count >= 0",
            name="ck_document_chunks_token_count",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["documents.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunks_document_id_chunk_index",
        ),
    )
    op.create_index(
        "ix_document_chunks_document_id",
        "document_chunks",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_chunks_document_id_page_number",
        "document_chunks",
        ["document_id", "page_number"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_document_chunks_document_id_page_number",
        table_name="document_chunks",
    )
    op.drop_index("ix_document_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")

    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("chunk_overlap_tokens")
        batch_op.drop_column("chunk_max_tokens")
        batch_op.drop_column("tokenizer_encoding")
