"""Alembic 0005 (auth, access control, investigations) on isolated temporary databases."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from starlette.testclient import TestClient

from app.db.init_db import verify_database_schema
from app.main import app
from tests.sprint2_support import BACKEND_ROOT, ApiEnv, build_api_env

NEW_TABLES = {"users", "auth_sessions", "investigations", "investigation_entries", "investigation_findings", "evidence_snapshots"}
NEW_DOCUMENT_COLUMNS = {"owner_user_id", "department", "access_level"}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def _config(db_path: Path) -> Config:
    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return config


def _snapshot(db_path: Path) -> tuple[set[str], set[str], list[tuple], int, int]:
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        columns = {c["name"] for c in inspector.get_columns("documents")}
        with engine.connect() as conn:
            docs = conn.execute(text("SELECT id, filename, sha256, status FROM documents ORDER BY filename")).all()
            chunks = conn.execute(text("SELECT COUNT(*) FROM document_chunks")).scalar_one()
            blocks = conn.execute(text("SELECT COUNT(*) FROM document_blocks")).scalar_one()
        return tables, columns, [tuple(d) for d in docs], chunks, blocks
    finally:
        engine.dispose()


def test_0005_downgrade_and_upgrade_preserve_documents_chunks_and_blocks(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        for name, body in (("a.txt", b"Alpha ledger line.\nSecond line."), ("b.csv", b"Item,Amount\nPaper,12\n")):
            doc_id = client.post("/documents", files={"file": (name, body, "text/plain")}).json()["id"]
            assert client.post(f"/documents/{doc_id}/process").status_code == 200
        assert client.post("/investigations", json={"title": "Kept until downgrade"}).status_code == 201
    env.engine.dispose()

    tables, columns, docs, chunks, blocks = _snapshot(env.db_path)
    assert NEW_TABLES <= tables and NEW_DOCUMENT_COLUMNS <= columns
    assert chunks >= 2 and blocks >= 2

    config = _config(env.db_path)
    command.downgrade(config, "0004_universal_provenance")
    down_tables, down_columns, down_docs, down_chunks, down_blocks = _snapshot(env.db_path)
    assert not (NEW_TABLES & down_tables)
    assert not (NEW_DOCUMENT_COLUMNS & down_columns)
    assert (down_docs, down_chunks, down_blocks) == (docs, chunks, blocks)

    command.upgrade(config, "head")
    up_tables, up_columns, up_docs, up_chunks, up_blocks = _snapshot(env.db_path)
    assert NEW_TABLES <= up_tables and NEW_DOCUMENT_COLUMNS <= up_columns
    assert (up_docs, up_chunks, up_blocks) == (docs, chunks, blocks)

    engine = create_engine(f"sqlite:///{env.db_path}")
    try:
        with engine.connect() as conn:
            levels = conn.execute(text("SELECT DISTINCT access_level FROM documents")).scalars().all()
            owners = conn.execute(text("SELECT COUNT(*) FROM documents WHERE owner_user_id IS NOT NULL")).scalar_one()
        assert levels == ["restricted"]  # pre-existing documents become admin-only, never broadly visible
        assert owners == 0
        verify_database_schema(engine)
    finally:
        engine.dispose()
