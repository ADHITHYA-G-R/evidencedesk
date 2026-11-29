"""Tests for Alembic 0004 universal provenance migration, legacy handling and locator serialization."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pymupdf
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, select, text

from app.core.config import settings
from app.db.init_db import verify_database_schema
from app.db.models.block import DocumentBlock
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.session import create_database_engine, create_write_session_factory
from app.services import document_processing, storage
from app.services.extraction import (
    LOCATOR_SCHEMA_VERSION,
    LocatorSerializationError,
    PdfPageLocator,
    SectionInfo,
    deserialize_section,
    deserialize_versioned_locator,
    serialize_section,
    serialize_versioned_locator,
)
from app.services.retrieval import DocumentScopeError, resolve_retrieval_scope

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL_ENV = "EVIDENCEDESK_DATABASE_URL"


def _alembic_config(database_path: Path) -> Config:
    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{database_path}")
    return config


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text_val in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text_val)
        return doc.tobytes()
    finally:
        doc.close()


def test_versioned_locator_and_section_serialization_roundtrip() -> None:
    locator = PdfPageLocator(page_number=3)
    raw = serialize_versioned_locator(locator)
    payload = json.loads(raw)
    assert payload["schema_version"] == LOCATOR_SCHEMA_VERSION
    assert payload["kind"] == "pdf.page"
    assert payload["page_number"] == 3

    restored = deserialize_versioned_locator(raw)
    assert restored == locator

    section = SectionInfo(heading_path=("Section 2", "Clause 2.1"))
    raw_sec = serialize_section(section)
    assert raw_sec is not None
    assert deserialize_section(raw_sec) == section
    assert serialize_section(None) is None
    assert deserialize_section(None) is None


def test_versioned_locator_rejects_bad_versions_and_unknown_kinds() -> None:
    with pytest.raises(LocatorSerializationError, match="schema_version"):
        deserialize_versioned_locator(json.dumps({"schema_version": 99, "kind": "pdf.page"}))

    with pytest.raises(LocatorSerializationError, match="Unknown or unregistered locator kind"):
        deserialize_versioned_locator(json.dumps({"schema_version": 1, "kind": "unknown_kind"}))

    with pytest.raises(LocatorSerializationError, match="Invalid locator JSON"):
        deserialize_versioned_locator("{bad json")


def test_upgrade_0003_to_0004_preserves_legacy_rows_and_downgrades_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "legacy_upgrade.db"
    alembic_cfg = _alembic_config(db_path)
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{db_path}")

    command.upgrade(alembic_cfg, "0003_processing_lease")

    legacy_doc_id = str(uuid.uuid4())
    legacy_chunk_id = str(uuid.uuid4())
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO documents (
                    id, filename, storage_path, sha256, file_size_bytes,
                    total_pages, status, tokenizer_encoding,
                    chunk_max_tokens, chunk_overlap_tokens
                ) VALUES (
                    :id, 'legacy.pdf', 'data/uploads/legacy.pdf', 'deadbeef', 120,
                    1, 'processed', 'cl100k_base', 400, 50
                )
                """
            ),
            {"id": legacy_doc_id},
        )
        conn.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, page_number, text, token_count
                ) VALUES (
                    :id, :doc_id, 0, 1, 'Legacy chunk text preserved intact', 5
                )
                """
            ),
            {"id": legacy_chunk_id, "doc_id": legacy_doc_id},
        )
    engine.dispose()

    command.upgrade(alembic_cfg, "head")

    runtime_engine = create_database_engine(f"sqlite:///{db_path}")
    try:
        verify_database_schema(runtime_engine)
        inspector = inspect(runtime_engine)
        chunk_indexes = {idx["name"] for idx in inspector.get_indexes("document_chunks")}
        assert {
            "ix_document_chunks_document_id",
            "ix_document_chunks_document_id_page_number",
            "ix_document_chunks_document_id_block_index",
        } <= chunk_indexes

        session_factory = create_write_session_factory(runtime_engine)
        with session_factory() as db:
            doc = db.get(Document, legacy_doc_id)
            assert doc is not None
            assert doc.requires_reprocessing is True
            assert doc.provenance_status == "legacy_reprocessing_required"
            assert doc.extractor_name is None
            assert doc.provenance_version is None

            chunk = db.get(DocumentChunk, legacy_chunk_id)
            assert chunk is not None
            assert chunk.text == "Legacy chunk text preserved intact"
            assert chunk.block_index is None
            assert chunk.char_start is None
            assert chunk.locator_json is None

            # FTS backfilled legacy chunk once (no duplicate rows)
            fts_count = db.execute(
                text("SELECT COUNT(*) FROM document_chunks_fts WHERE chunk_id = :cid"),
                {"cid": legacy_chunk_id},
            ).scalar()
            assert fts_count == 1

            # Scope resolution blocks legacy documents until reprocessed
            with pytest.raises(DocumentScopeError, match="legacy"):
                resolve_retrieval_scope(db)
            with pytest.raises(DocumentScopeError, match="reprocessing required"):
                resolve_retrieval_scope(db, [legacy_doc_id])
    finally:
        runtime_engine.dispose()

    # Downgrade back to 0003 and confirm schema cleanliness and preserved legacy rows
    command.downgrade(alembic_cfg, "0003_processing_lease")
    check_engine = create_engine(f"sqlite:///{db_path}")
    try:
        inspector = inspect(check_engine)
        tables = set(inspector.get_table_names())
        assert "document_blocks" not in tables
        assert "chunk_embeddings" not in tables
        assert "document_chunks_fts" not in tables
        with check_engine.connect() as conn:
            ver = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
            assert ver == "0003_processing_lease"
            cnt = conn.execute(
                text("SELECT COUNT(*) FROM document_chunks WHERE id = :cid"),
                {"cid": legacy_chunk_id},
            ).scalar()
            assert cnt == 1
    finally:
        check_engine.dispose()


def test_reprocessing_legacy_document_upgrades_provenance_and_enables_retrieval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    uploads_dir = project_root / "data" / "uploads"
    uploads_dir.mkdir(parents=True)
    db_path = project_root / "data" / "test.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", uploads_dir)
    monkeypatch.setattr(settings, "embedding_provider", "none")
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{db_path}")

    command.upgrade(_alembic_config(db_path), "0003_processing_lease")

    doc_id = str(uuid.uuid4())
    pdf_bytes = _make_pdf(["Reprocessed universal clause: 30 calendar days."])
    storage_rel = f"data/uploads/{doc_id}.pdf"
    (project_root / storage_rel).write_bytes(pdf_bytes)

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO documents (
                    id, filename, storage_path, sha256, file_size_bytes,
                    total_pages, status, tokenizer_encoding,
                    chunk_max_tokens, chunk_overlap_tokens
                ) VALUES (
                    :id, 'reprocess_legacy.pdf', :path, 'abc123', :size,
                    1, 'processed', 'cl100k_base', 400, 50
                )
                """
            ),
            {"id": doc_id, "path": storage_rel, "size": len(pdf_bytes)},
        )
        conn.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_index, page_number, text, token_count
                ) VALUES (
                    :id, :doc_id, 0, 1, 'Old legacy text that must be replaced', 7
                )
                """
            ),
            {"id": str(uuid.uuid4()), "doc_id": doc_id},
        )
    engine.dispose()

    command.upgrade(_alembic_config(db_path), "head")

    runtime_engine = create_database_engine(f"sqlite:///{db_path}")
    session_factory = create_write_session_factory(runtime_engine)
    monkeypatch.setattr(document_processing, "SessionLocal", session_factory)
    try:
        with session_factory() as db:
            result = document_processing.process_document(db, doc_id)
            assert result.status == DocumentStatus.PROCESSED
            assert result.provenance_version == "1"

        with session_factory() as db:
            doc = db.get(Document, doc_id)
            assert doc is not None
            assert doc.requires_reprocessing is False
            assert doc.provenance_status == "verified"

            blocks = db.scalars(
                select(DocumentBlock).where(DocumentBlock.document_id == doc_id)
            ).all()
            assert len(blocks) == 1

            chunks = db.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
            ).all()
            assert len(chunks) == 1
            assert "30 calendar days" in chunks[0].text

            # Old legacy FTS text was deleted when chunks were replaced.
            old_hits = db.execute(
                text(
                    "SELECT COUNT(*) FROM document_chunks_fts "
                    "WHERE document_chunks_fts MATCH '\"legacy\"'"
                )
            ).scalar()
            assert old_hits == 0

            scope = resolve_retrieval_scope(db)
            assert scope.eligible_document_ids == (doc_id,)
    finally:
        runtime_engine.dispose()
