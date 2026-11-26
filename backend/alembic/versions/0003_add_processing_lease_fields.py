"""Add processing lease ownership fields to documents.

Revision ID: 0003_processing_lease
Revises: 0002_chunks
Create Date: 2026-11-25
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_processing_lease"
down_revision: Union[str, Sequence[str], None] = "0002_chunks"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    document_columns = {
        column["name"] for column in inspector.get_columns("documents")
    }

    with op.batch_alter_table("documents") as batch_op:
        if "processing_attempt_id" not in document_columns:
            batch_op.add_column(
                sa.Column("processing_attempt_id", sa.String(length=36), nullable=True)
            )
        if "processing_started_at" not in document_columns:
            batch_op.add_column(
                sa.Column(
                    "processing_started_at",
                    sa.DateTime(timezone=True),
                    nullable=True,
                )
            )
        if "processing_lease_expires_at" not in document_columns:
            batch_op.add_column(
                sa.Column(
                    "processing_lease_expires_at",
                    sa.DateTime(timezone=True),
                    nullable=True,
                )
            )


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch_op:
        batch_op.drop_column("processing_lease_expires_at")
        batch_op.drop_column("processing_started_at")
        batch_op.drop_column("processing_attempt_id")
