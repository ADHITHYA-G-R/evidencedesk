"""Add universal evidence provenance, FTS5 index and embedding vectors.

Revision ID: 0004_universal_provenance
Revises: 0003_processing_lease
Create Date: 2026-11-26
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

from app.db.fts import (
    BACKFILL_FTS_FROM_CHUNKS_SQL,
    CREATE_FTS_DDL_STATEMENTS,
    DROP_FTS_OBJECTS_SQL,
    REBUILD_FTS_FROM_CHUNKS_SQL,
)

revision: str = "0004_universal_provenance"
down_revision: Union[str, Sequence[str], None] = "0003_processing_lease"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())

    # 1. Extend documents with nullable universal extraction/chunking provenance.
    document_columns = {
        column["name"] for column in inspector.get_columns("documents")
    }
    docs_recreate = "never" if bind.dialect.name == "sqlite" else "auto"
    with op.batch_alter_table("documents", recreate=docs_recreate) as batch_op:
        if "total_blocks" not in document_columns:
            batch_op.add_column(sa.Column("total_blocks", sa.Integer(), nullable=True))
        if "document_format" not in document_columns:
            batch_op.add_column(
                sa.Column("document_format", sa.String(length=32), nullable=True)
            )
        if "mime_type" not in document_columns:
            batch_op.add_column(
                sa.Column("mime_type", sa.String(length=128), nullable=True)
            )
        if "extractor_name" not in document_columns:
            batch_op.add_column(
                sa.Column("extractor_name", sa.String(length=128), nullable=True)
            )
        if "extractor_version" not in document_columns:
            batch_op.add_column(
                sa.Column("extractor_version", sa.String(length=64), nullable=True)
            )
        if "extractor_engine" not in document_columns:
            batch_op.add_column(
                sa.Column("extractor_engine", sa.String(length=128), nullable=True)
            )
        if "extractor_engine_version" not in document_columns:
            batch_op.add_column(
                sa.Column(
                    "extractor_engine_version",
                    sa.String(length=64),
                    nullable=True,
                )
            )
        if "chunker_version" not in document_columns:
            batch_op.add_column(
                sa.Column("chunker_version", sa.String(length=64), nullable=True)
            )
        if "provenance_version" not in document_columns:
            batch_op.add_column(
                sa.Column("provenance_version", sa.String(length=32), nullable=True)
            )
        # SQLite uses dynamic TEXT affinity regardless of declared VARCHAR(64)/(128);
        # altering column type in-place via SQLite batch recreation would DROP TABLE
        # documents while PRAGMA foreign_keys=ON is active and CASCADE-delete chunks!
        if bind.dialect.name != "sqlite":
            batch_op.alter_column(
                "tokenizer_encoding",
                existing_type=sa.String(length=64),
                type_=sa.String(length=128),
                existing_nullable=True,
            )

    # 2. Create document_blocks table for immutable source verification.
    if "document_blocks" not in existing_tables:
        op.create_table(
            "document_blocks",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("document_id", sa.String(length=36), nullable=False),
            sa.Column("block_index", sa.Integer(), nullable=False),
            sa.Column("unit", sa.String(length=64), nullable=False),
            sa.Column("locator_schema_version", sa.Integer(), nullable=False),
            sa.Column("locator_kind", sa.String(length=128), nullable=False),
            sa.Column("locator_json", sa.Text(), nullable=False),
            sa.Column("section_json", sa.Text(), nullable=True),
            sa.Column("content_type", sa.String(length=32), nullable=False),
            sa.Column("has_text", sa.Boolean(), nullable=False),
            sa.Column("text_sha256", sa.String(length=64), nullable=False),
            sa.Column("text", sa.Text(), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
            sa.CheckConstraint(
                "block_index >= 0",
                name="ck_document_blocks_block_index",
            ),
            sa.CheckConstraint(
                "locator_schema_version >= 1",
                name="ck_document_blocks_locator_schema_version",
            ),
            sa.ForeignKeyConstraint(
                ["document_id"],
                ["documents.id"],
                ondelete="CASCADE",
            ),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "document_id",
                "block_index",
                name="uq_document_blocks_document_id_block_index",
            ),
        )
        op.create_index(
            "ix_document_blocks_document_id",
            "document_blocks",
            ["document_id"],
            unique=False,
        )

    # 3. Extend document_chunks with nullable provenance (legacy rows keep NULLs).
    # Drop FTS sync triggers if present before batch-rebuilding document_chunks.
    if bind.dialect.name == "sqlite":
        for stmt in DROP_FTS_OBJECTS_SQL[:3]:
            op.execute(sa.text(stmt))

    chunk_columns = {
        column["name"] for column in inspector.get_columns("document_chunks")
    }
    chunk_checks = {
        chk["name"] for chk in inspector.get_check_constraints("document_chunks")
    }
    chunk_indexes = {
        idx["name"] for idx in inspector.get_indexes("document_chunks")
    }

    with op.batch_alter_table("document_chunks", recreate="always") as batch_op:
        batch_op.alter_column(
            "page_number",
            existing_type=sa.Integer(),
            nullable=True,
        )
        if "source_block_id" not in chunk_columns:
            batch_op.add_column(
                sa.Column("source_block_id", sa.String(length=36), nullable=True)
            )
            batch_op.create_foreign_key(
                "fk_document_chunks_source_block_id",
                "document_blocks",
                ["source_block_id"],
                ["id"],
                ondelete="SET NULL",
            )
        if "block_index" not in chunk_columns:
            batch_op.add_column(sa.Column("block_index", sa.Integer(), nullable=True))
        if "char_start" not in chunk_columns:
            batch_op.add_column(sa.Column("char_start", sa.Integer(), nullable=True))
        if "char_end" not in chunk_columns:
            batch_op.add_column(sa.Column("char_end", sa.Integer(), nullable=True))
        if "locator_schema_version" not in chunk_columns:
            batch_op.add_column(
                sa.Column("locator_schema_version", sa.Integer(), nullable=True)
            )
        if "locator_kind" not in chunk_columns:
            batch_op.add_column(
                sa.Column("locator_kind", sa.String(length=128), nullable=True)
            )
        if "locator_json" not in chunk_columns:
            batch_op.add_column(sa.Column("locator_json", sa.Text(), nullable=True))
        if "section_json" not in chunk_columns:
            batch_op.add_column(sa.Column("section_json", sa.Text(), nullable=True))
        if "content_type" not in chunk_columns:
            batch_op.add_column(
                sa.Column("content_type", sa.String(length=32), nullable=True)
            )
        if "ck_document_chunks_page_number" in chunk_checks:
            batch_op.drop_constraint(
                "ck_document_chunks_page_number",
                type_="check",
            )
        batch_op.create_check_constraint(
            "ck_document_chunks_page_number",
            "page_number IS NULL OR page_number >= 1",
        )
        if "ck_document_chunks_block_index" not in chunk_checks:
            batch_op.create_check_constraint(
                "ck_document_chunks_block_index",
                "block_index IS NULL OR block_index >= 0",
            )
        if "ck_document_chunks_char_offsets" not in chunk_checks:
            batch_op.create_check_constraint(
                "ck_document_chunks_char_offsets",
                "char_start IS NULL OR (char_start >= 0 AND char_end > char_start)",
            )
        if "ck_document_chunks_locator_schema_version" not in chunk_checks:
            batch_op.create_check_constraint(
                "ck_document_chunks_locator_schema_version",
                "locator_schema_version IS NULL OR locator_schema_version >= 1",
            )
        if "ck_document_chunks_provenance_complete" not in chunk_checks:
            batch_op.create_check_constraint(
                "ck_document_chunks_provenance_complete",
                "("
                "block_index IS NULL AND char_start IS NULL AND char_end IS NULL "
                "AND locator_schema_version IS NULL AND locator_kind IS NULL "
                "AND locator_json IS NULL AND content_type IS NULL"
                ") OR ("
                "block_index IS NOT NULL AND char_start IS NOT NULL AND char_end IS NOT NULL "
                "AND locator_schema_version IS NOT NULL AND locator_kind IS NOT NULL "
                "AND locator_json IS NOT NULL AND content_type IS NOT NULL"
                ")",
            )

    if "ix_document_chunks_document_id_block_index" not in chunk_indexes:
        op.create_index(
            "ix_document_chunks_document_id_block_index",
            "document_chunks",
            ["document_id", "block_index"],
            unique=False,
        )

    # 4. Create SQLite FTS5 virtual table + sync triggers and backfill existing chunks.
    if bind.dialect.name == "sqlite":
        for stmt in CREATE_FTS_DDL_STATEMENTS:
            op.execute(sa.text(stmt))
        op.execute(sa.text(REBUILD_FTS_FROM_CHUNKS_SQL))
        op.execute(sa.text(BACKFILL_FTS_FROM_CHUNKS_SQL))

    # 5. Create chunk_embeddings table.
    if "chunk_embeddings" not in existing_tables:
        op.create_table(
            "chunk_embeddings",
            sa.Column("id", sa.String(length=36), nullable=False),
            sa.Column("chunk_id", sa.String(length=36), nullable=False),
            sa.Column("document_id", sa.String(length=36), nullable=False),
            sa.Column("provider", sa.String(length=64), nullable=False),
            sa.Column("model_name", sa.String(length=255), nullable=False),
            sa.Column("model_version", sa.String(length=128), nullable=False),
            sa.Column("dimensions", sa.Integer(), nullable=False),
            sa.Column("processing_signature", sa.String(length=255), nullable=False),
            sa.Column("embedding_blob", sa.LargeBinary(), nullable=False),
            sa.Column("l2_norm", sa.Float(), nullable=False),
            sa.Column(
                "created_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("CURRENT_TIMESTAMP"),
                nullable=False,
            ),
            sa.CheckConstraint(
                "dimensions >= 1",
                name="ck_chunk_embeddings_dimensions",
            ),
            sa.CheckConstraint(
                "l2_norm > 0.0",
                name="ck_chunk_embeddings_l2_norm",
            ),
            sa.ForeignKeyConstraint(
                ["chunk_id"],
                ["document_chunks.id"],
                ondelete="CASCADE",
            ),
            sa.ForeignKeyConstraint(
                ["document_id"],
                ["documents.id"],
                ondelete="CASCADE",
            ),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint(
                "chunk_id",
                "provider",
                "model_name",
                "model_version",
                "dimensions",
                name="uq_chunk_embeddings_chunk_model",
            ),
        )
        op.create_index(
            "ix_chunk_embeddings_lookup",
            "chunk_embeddings",
            ["provider", "model_name", "model_version", "dimensions", "document_id"],
            unique=False,
        )
        op.create_index(
            "ix_chunk_embeddings_document_id",
            "chunk_embeddings",
            ["document_id"],
            unique=False,
        )


def downgrade() -> None:
    bind = op.get_bind()

    op.drop_index("ix_chunk_embeddings_document_id", table_name="chunk_embeddings")
    op.drop_index("ix_chunk_embeddings_lookup", table_name="chunk_embeddings")
    op.drop_table("chunk_embeddings")

    if bind.dialect.name == "sqlite":
        for stmt in DROP_FTS_OBJECTS_SQL:
            op.execute(sa.text(stmt))

    op.drop_index(
        "ix_document_chunks_document_id_block_index",
        table_name="document_chunks",
    )
    with op.batch_alter_table("document_chunks", recreate="always") as batch_op:
        batch_op.drop_constraint(
            "ck_document_chunks_provenance_complete",
            type_="check",
        )
        batch_op.drop_constraint(
            "ck_document_chunks_locator_schema_version",
            type_="check",
        )
        batch_op.drop_constraint("ck_document_chunks_char_offsets", type_="check")
        batch_op.drop_constraint("ck_document_chunks_block_index", type_="check")
        batch_op.drop_constraint("ck_document_chunks_page_number", type_="check")
        batch_op.create_check_constraint(
            "ck_document_chunks_page_number",
            "page_number >= 1",
        )
        batch_op.drop_constraint(
            "fk_document_chunks_source_block_id",
            type_="foreignkey",
        )
        batch_op.drop_column("content_type")
        batch_op.drop_column("section_json")
        batch_op.drop_column("locator_json")
        batch_op.drop_column("locator_kind")
        batch_op.drop_column("locator_schema_version")
        batch_op.drop_column("char_end")
        batch_op.drop_column("char_start")
        batch_op.drop_column("block_index")
        batch_op.drop_column("source_block_id")
        batch_op.alter_column(
            "page_number",
            existing_type=sa.Integer(),
            nullable=False,
        )

    op.drop_index("ix_document_blocks_document_id", table_name="document_blocks")
    op.drop_table("document_blocks")

    docs_recreate = "never" if bind.dialect.name == "sqlite" else "auto"
    with op.batch_alter_table("documents", recreate=docs_recreate) as batch_op:
        if bind.dialect.name != "sqlite":
            batch_op.alter_column(
                "tokenizer_encoding",
                existing_type=sa.String(length=128),
                type_=sa.String(length=64),
                existing_nullable=True,
            )
        batch_op.drop_column("provenance_version")
        batch_op.drop_column("chunker_version")
        batch_op.drop_column("extractor_engine_version")
        batch_op.drop_column("extractor_engine")
        batch_op.drop_column("extractor_version")
        batch_op.drop_column("extractor_name")
        batch_op.drop_column("mime_type")
        batch_op.drop_column("document_format")
        batch_op.drop_column("total_blocks")
