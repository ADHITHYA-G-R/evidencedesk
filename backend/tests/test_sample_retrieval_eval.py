"""Practical retrieval evaluation against the 5 sample PDFs and gold_question_set.json.

Evaluates real SQLite FTS5 BM25 lexical retrieval across all 15 gold questions.
Does NOT simulate or score LLM answer accuracy because no live LLM credentials
are configured in this workspace.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import select
from starlette.testclient import TestClient

from app.core.config import settings
from app.db import session as db_session
from app.db.models.block import DocumentBlock
from app.db.session import create_database_engine, create_write_session_factory, get_db
from app.main import app
from app.services import document_processing, storage
from app.services.extraction import PdfPageLocator
from app.services.retrieval import RetrievalMode, retrieve_evidence

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
SAMPLE_DIR = REPO_ROOT / "sample_documents"
GOLD_PATH = SAMPLE_DIR / "gold_question_set.json"


def test_sample_documents_end_to_end_ingest_process_and_gold_retrieval_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not GOLD_PATH.is_file():
        pytest.skip("sample_documents/gold_question_set.json not found.")

    project_root = tmp_path / "eval_proj"
    uploads_dir = project_root / "data" / "uploads"
    uploads_dir.mkdir(parents=True)
    db_path = project_root / "data" / "eval.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", uploads_dir)
    monkeypatch.setattr(settings, "embedding_provider", "none")
    monkeypatch.setattr(settings, "llm_provider", "none")
    monkeypatch.setenv("EVIDENCEDESK_DATABASE_URL", f"sqlite:///{db_path}")

    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    command.upgrade(cfg, "head")

    engine = create_database_engine(f"sqlite:///{db_path}")
    session_factory = create_write_session_factory(engine)
    monkeypatch.setattr(document_processing, "SessionLocal", session_factory)
    monkeypatch.setattr(db_session, "engine", engine)

    def _override_get_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db

    try:
        sample_pdfs = sorted(SAMPLE_DIR.glob("*.pdf"))
        assert len(sample_pdfs) == 5

        with TestClient(app) as client:
            batch_resp = client.post(
                "/documents/batch",
                files=[
                    ("files", (pdf.name, pdf.read_bytes(), "application/pdf"))
                    for pdf in sample_pdfs
                ],
            )
            assert batch_resp.status_code == 201
            uploaded = batch_resp.json()["uploaded"]
            assert len(uploaded) == 5

            doc_id_by_name = {item["filename"]: item["id"] for item in uploaded}
            for doc_id in doc_id_by_name.values():
                proc = client.post(f"/documents/{doc_id}/process")
                assert proc.status_code == 200
                assert proc.json()["provenance_version"] == "1"

        gold_items = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
        assert len(gold_items) == 15

        answerable_hits = 0
        answerable_total = 0
        cross_doc_hit_both = False

        with session_factory() as db:
            blocks_by_doc_and_idx = {
                (b.document_id, b.block_index): b
                for b in db.scalars(select(DocumentBlock)).all()
            }

            for item in gold_items:
                result = retrieve_evidence(
                    db,
                    item["question"],
                    top_k=8,
                    embedding_provider=None,
                )
                assert result.mode is RetrievalMode.LEXICAL_ONLY

                # Verify exact source slice provenance on every retrieved chunk
                for ev in result.evidences:
                    block = blocks_by_doc_and_idx[(ev.document_id, ev.block_index)]
                    assert block.text[ev.char_start : ev.char_end] == ev.text

                expected_files = [
                    part.strip() for part in item["source_file"].split(";") if part.strip()
                ]
                expected_pages = item["source_pages"]
                if not expected_pages:
                    continue

                answerable_total += 1
                retrieved_pairs = {
                    (
                        ev.filename,
                        ev.locator.page_number
                        if isinstance(ev.locator, PdfPageLocator)
                        else None,
                    )
                    for ev in result.evidences
                }
                if item["answerability"] == "cross_document":
                    # Must hit BOTH expected documents for cross-doc questions
                    matched_both = all(
                        (fname, pnum) in retrieved_pairs
                        for fname, pnum in zip(expected_files, expected_pages, strict=True)
                    )
                    if matched_both:
                        answerable_hits += 1
                        cross_doc_hit_both = True
                else:
                    if any(
                        (expected_files[0], pnum) in retrieved_pairs
                        for pnum in expected_pages
                    ):
                        answerable_hits += 1

        assert answerable_total == 14
        assert answerable_hits == answerable_total, (
            f"Sample gold retrieval hit {answerable_hits}/{answerable_total}"
        )
        assert cross_doc_hit_both is True
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
