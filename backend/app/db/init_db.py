"""Database schema verification (Alembic is the schema authority)."""

from __future__ import annotations

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from app.db.models import Document, DocumentChunk  # noqa: F401
from app.db.session import engine, read_only_engine
from app.db.url import describe_database_url

# Columns required by the current application models / Alembic head.
REQUIRED_DOCUMENT_COLUMNS = {
    "id",
    "filename",
    "storage_path",
    "sha256",
    "file_size_bytes",
    "total_pages",
    "status",
    "processing_error",
    "tokenizer_encoding",
    "chunk_max_tokens",
    "chunk_overlap_tokens",
    "processing_attempt_id",
    "processing_started_at",
    "processing_lease_expires_at",
    "created_at",
    "updated_at",
}

REQUIRED_TABLES = {"documents", "document_chunks"}


class DatabaseSchemaError(RuntimeError):
    """Raised when the database schema does not match the expected revision."""


def verify_database_schema(bind: Engine = engine) -> None:
    """Ensure the database already has the schema expected by this release.

    Does not create tables, alter columns, stamp Alembic, or run migrations.
    Operators must apply migrations explicitly:

        set EVIDENCEDESK_DATABASE_URL=sqlite:///...
        alembic upgrade head
    """
    inspector = inspect(read_only_engine(bind))
    target = describe_database_url(bind.url)
    table_names = set(inspector.get_table_names())
    missing_tables = REQUIRED_TABLES - table_names
    if missing_tables:
        raise DatabaseSchemaError(
            f"Database schema ({target}) is missing required tables "
            f"{sorted(missing_tables)}. Apply Alembic migrations with "
            "EVIDENCEDESK_DATABASE_URL set explicitly "
            "(alembic upgrade head). Automatic create_all is disabled."
        )

    document_columns = {
        column["name"] for column in inspector.get_columns("documents")
    }
    missing_columns = REQUIRED_DOCUMENT_COLUMNS - document_columns
    if missing_columns:
        raise DatabaseSchemaError(
            f"Database schema ({target}) is outdated; documents is missing "
            f"columns {sorted(missing_columns)}. Apply Alembic migrations with "
            "EVIDENCEDESK_DATABASE_URL set explicitly "
            "(alembic upgrade head). Automatic create_all is disabled."
        )


def initialize_database() -> None:
    """Verify schema at application startup without mutating the database."""
    verify_database_schema(engine)


if __name__ == "__main__":
    try:
        initialize_database()
    except DatabaseSchemaError as exc:
        print(f"Schema check failed: {exc}")
        raise SystemExit(1) from exc
    print("Database schema matches the expected EvidenceDesk revision.")
