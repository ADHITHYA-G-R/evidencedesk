"""Tests for POST /documents/{document_id}/process and processing leases."""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import anyio
import pymupdf
import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import create_engine, event, inspect, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker
from starlette.testclient import TestClient

from app.core.config import settings
from app.db.base import Base
from app.db.init_db import DatabaseSchemaError, verify_database_schema
from app.db.models.block import DocumentBlock
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.session import (
    create_database_engine,
    create_write_session_factory,
    get_db,
)
from app.main import app
from app.services import document_processing, storage
from app.services.chunking import ChunkingConfig, chunk_document
from app.services.extraction import DocumentFormat, create_default_registry
from app.services.tokenization import get_default_tokenizer

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL_ENV = "EVIDENCEDESK_DATABASE_URL"


def _make_pdf(page_texts: list[str | None]) -> bytes:
    document = pymupdf.open()
    try:
        for text_value in page_texts:
            page = document.new_page()
            if text_value is not None:
                page.insert_text((72, 72), text_value)
        return document.tobytes()
    finally:
        document.close()


def _alembic_config(database_path: Path) -> Config:
    alembic_cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    return alembic_cfg


@pytest.fixture
def process_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Path, sessionmaker[Session]]]:
    """Isolate uploads and SQLite for document processing tests."""
    project_root = tmp_path / "project"
    upload_directory = project_root / "data" / "uploads"
    upload_directory.mkdir(parents=True)
    database_path = project_root / "data" / "test_process.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", upload_directory)

    engine = create_database_engine(
        f"sqlite:///{database_path}",
        connect_args={"timeout": 30},
    )
    testing_session_local = create_write_session_factory(engine)
    Base.metadata.create_all(bind=engine)

    def _override_get_db() -> Iterator[Session]:
        database = testing_session_local()
        try:
            yield database
        finally:
            database.close()

    app.dependency_overrides[get_db] = _override_get_db
    monkeypatch.setattr(document_processing, "SessionLocal", testing_session_local)

    try:
        yield project_root, testing_session_local
    finally:
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _post_upload(filename: str, content: bytes) -> Response:
    async def _request() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/documents",
                files={"file": (filename, content, "application/pdf")},
            )

    return anyio.run(_request)


def _post_process(document_id: str) -> Response:
    async def _request() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.post(f"/documents/{document_id}/process")

    return anyio.run(_request)


def _post_extract(filename: str, content: bytes) -> Response:
    async def _request() -> Response:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            return await client.post(
                "/documents/extract",
                files={"file": (filename, content, "application/pdf")},
            )

    return anyio.run(_request)


def test_process_document_success(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Process success page one", "Page two content"])
    upload = _post_upload("report.pdf", pdf_bytes)
    assert upload.status_code == 201
    document_id = upload.json()["id"]
    assert upload.json()["status"] == DocumentStatus.UPLOADED.value

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.tokenizer_encoding is None
        assert document.chunk_max_tokens is None
        assert document.chunk_overlap_tokens is None

    response = _post_process(document_id)
    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == document_id
    assert payload["filename"] == "report.pdf"
    assert payload["status"] == DocumentStatus.PROCESSED.value
    assert payload["total_pages"] == 2
    assert payload["chunk_count"] >= 1
    assert payload["tokenizer_encoding"] == settings.tokenizer_encoding
    assert payload["chunk_max_tokens"] == settings.chunk_max_tokens
    assert payload["chunk_overlap_tokens"] == settings.chunk_overlap_tokens
    assert "updated_at" in payload
    assert "text" not in payload
    assert "storage_path" not in payload

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.processing_attempt_id is None
        assert document.processing_lease_expires_at is None


def test_processing_transactions_use_begin_immediate(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    """Claim, chunk replacement and completion must keep the write lock up front."""
    _, session_factory = process_env
    engine = session_factory.kw["bind"]
    upload = _post_upload("immediate.pdf", _make_pdf(["Immediate write lock"]))
    assert upload.status_code == 201

    begins: list[str] = []

    def _trace(conn, cursor, statement, parameters, context, executemany):  # noqa: ANN001
        if statement.strip().upper().startswith("BEGIN"):
            begins.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", _trace)
    try:
        response = _post_process(upload.json()["id"])
    finally:
        event.remove(engine, "before_cursor_execute", _trace)

    assert response.status_code == 200
    assert len(begins) >= 3
    assert set(begins) == {"BEGIN IMMEDIATE"}


def test_persisted_chunks_match_chunker_output(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = process_env
    pdf_bytes = _make_pdf(["Chunk field verification", None, "Third page text"])
    document_id = _post_upload("fields.pdf", pdf_bytes).json()["id"]

    response = _post_process(document_id)
    assert response.status_code == 200

    normalized = create_default_registry().extract(DocumentFormat.PDF, pdf_bytes)
    tokenizer = get_default_tokenizer(settings.tokenizer_encoding)
    expected = chunk_document(
        normalized,
        config=ChunkingConfig(
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
        ),
        tokenizer=tokenizer,
    ).chunks

    with session_factory() as database:
        blocks = {
            block.block_index: block
            for block in database.scalars(
                select(DocumentBlock)
                .where(DocumentBlock.document_id == document_id)
                .order_by(DocumentBlock.block_index)
            ).all()
        }
        assert len(blocks) == len(normalized.blocks)
        rows = database.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert len(rows) == len(expected)
        assert response.json()["chunk_count"] == len(expected)
        for row, chunk in zip(rows, expected, strict=True):
            assert row.chunk_index == chunk.chunk_index
            assert row.block_index == chunk.block_index
            assert row.char_start == chunk.char_start
            assert row.char_end == chunk.char_end
            assert row.text == chunk.text
            assert row.token_count == chunk.token_count
            assert uuid.UUID(row.id)
            block = blocks[row.block_index]
            assert row.source_block_id == block.id
            assert block.text[row.char_start : row.char_end] == row.text

        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED
        assert document.has_universal_provenance is True
        assert document.tokenizer_encoding == settings.tokenizer_encoding
        assert document.chunk_max_tokens == settings.chunk_max_tokens
        assert document.chunk_overlap_tokens == settings.chunk_overlap_tokens
        assert (project_root / document.storage_path).is_file()


def test_zero_chunk_document_is_processed(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf([None, None])
    document_id = _post_upload("blank.pdf", pdf_bytes).json()["id"]

    response = _post_process(document_id)
    assert response.status_code == 200
    assert response.json()["chunk_count"] == 0
    assert response.json()["status"] == DocumentStatus.PROCESSED.value

    with session_factory() as database:
        chunks = database.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        assert chunks == []
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED


def test_reprocessing_replaces_chunks(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Original evidence text for reprocessing"])
    document_id = _post_upload("reprocess.pdf", pdf_bytes).json()["id"]

    first = _post_process(document_id)
    assert first.status_code == 200
    first_count = first.json()["chunk_count"]

    with session_factory() as database:
        first_ids = {
            chunk.id
            for chunk in database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        }

    second = _post_process(document_id)
    assert second.status_code == 200
    assert second.json()["chunk_count"] == first_count

    with session_factory() as database:
        rows = database.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        second_ids = {chunk.id for chunk in rows}
        assert len(rows) == first_count
        assert first_ids.isdisjoint(second_ids)
        assert [
            chunk.chunk_index for chunk in sorted(rows, key=lambda item: item.chunk_index)
        ] == list(range(first_count))


def test_process_missing_document(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    response = _post_process(str(uuid.uuid4()))
    assert response.status_code == 404


def test_process_missing_stored_pdf(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = process_env
    pdf_bytes = _make_pdf(["Missing file after upload"])
    upload = _post_upload("missing-file.pdf", pdf_bytes)
    document_id = upload.json()["id"]
    storage_path = upload.json()["storage_path"]
    (project_root / storage_path).unlink()

    response = _post_process(document_id)
    assert response.status_code == 409
    detail = response.json()["detail"].lower()
    assert "missing" in detail or "not found" in detail or "inaccessible" in detail

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.FAILED
        assert document.processing_error is not None
        assert document.processing_attempt_id is None
        assert (
            database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            ).all()
            == []
        )


def test_corrupt_pdf_marks_failed(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = process_env
    pdf_bytes = _make_pdf(["Will be overwritten with corrupt bytes"])
    upload = _post_upload("corrupt.pdf", pdf_bytes)
    document_id = upload.json()["id"]
    storage_path = upload.json()["storage_path"]
    (project_root / storage_path).write_bytes(b"%PDF-1.4\nnot-a-real-pdf-body")

    response = _post_process(document_id)
    assert response.status_code == 500
    assert "detail" in response.json()

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.FAILED
        assert document.processing_error is not None
        assert (project_root / storage_path).is_file()


def test_failure_preserves_previous_committed_chunks(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Stable chunk content for preservation"])
    document_id = _post_upload("preserve.pdf", pdf_bytes).json()["id"]
    assert _post_process(document_id).status_code == 200

    with session_factory() as database:
        original_rows = database.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        original_snapshot = [
            (row.id, row.chunk_index, row.text, row.token_count)
            for row in original_rows
        ]

    def _boom(*_args, **_kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError("simulated chunk replacement failure")

    monkeypatch.setattr(document_processing, "chunk_normalized_document", _boom)

    response = _post_process(document_id)
    assert response.status_code == 500

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.FAILED
        preserved = database.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        preserved_snapshot = [
            (row.id, row.chunk_index, row.text, row.token_count)
            for row in preserved
        ]
        assert preserved_snapshot == original_snapshot


def test_tx_b_failure_after_delete_restores_previous_chunks(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Chunks must survive mid-transaction failure"])
    document_id = _post_upload("txb-rollback.pdf", pdf_bytes).json()["id"]
    assert _post_process(document_id).status_code == 200

    with session_factory() as database:
        original_snapshot = [
            (row.id, row.chunk_index, row.text, row.token_count)
            for row in database.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        ]

    def _boom_after_delete() -> None:
        raise RuntimeError("simulated failure after chunk delete")

    monkeypatch.setattr(document_processing, "_tx_b_after_delete_hook", _boom_after_delete)

    response = _post_process(document_id)
    assert response.status_code == 500

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.FAILED
        restored = [
            (row.id, row.chunk_index, row.text, row.token_count)
            for row in database.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_index)
            )
        ]
        assert restored == original_snapshot


def test_concurrent_full_process_requests_conflict(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlapping process requests: active lease yields 409; one chunk set."""
    _, session_factory = process_env
    monkeypatch.setattr(settings, "processing_lease_renewal_interval_seconds", 0)
    pdf_bytes = _make_pdf(["Concurrent full processing guard"])
    document_id = _post_upload("concurrent-full.pdf", pdf_bytes).json()["id"]

    original_extract = document_processing.extract_document_bytes
    holding = threading.Event()
    release = threading.Event()
    first_result: dict[str, object] = {}

    def _holding_extract(pdf_bytes_arg: bytes, document_format=DocumentFormat.PDF):  # noqa: ANN001, ANN202
        holding.set()
        assert release.wait(timeout=30)
        return original_extract(pdf_bytes_arg, document_format)

    monkeypatch.setattr(document_processing, "extract_document_bytes", _holding_extract)

    def _first_worker() -> None:
        with TestClient(app) as client:
            first_result["response"] = client.post(f"/documents/{document_id}/process")

    first_thread = threading.Thread(target=_first_worker)
    first_thread.start()
    assert holding.wait(timeout=30)

    with TestClient(app) as client:
        conflict = client.post(f"/documents/{document_id}/process")
    assert conflict.status_code == 409
    assert "already being processed" in conflict.json()["detail"].lower()

    release.set()
    first_thread.join(timeout=60)
    success = first_result["response"]
    assert success is not None
    assert getattr(success, "status_code") == 200
    assert success.json()["status"] == DocumentStatus.PROCESSED.value

    with session_factory() as database:
        rows = database.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
        assert len(rows) == success.json()["chunk_count"]
        assert [row.chunk_index for row in rows] == list(range(len(rows)))
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED


def test_active_lease_prevents_another_claim(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Active lease blocks reclaim"])
    document_id = _post_upload("active-lease.pdf", pdf_bytes).json()["id"]

    now = datetime.now(timezone.utc)
    with session_factory() as database:
        database.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                status=DocumentStatus.PROCESSING,
                processing_attempt_id=str(uuid.uuid4()),
                processing_started_at=now,
                processing_lease_expires_at=now + timedelta(minutes=5),
            )
        )
        database.commit()

    response = _post_process(document_id)
    assert response.status_code == 409
    assert "already being processed" in response.json()["detail"]


def test_expired_lease_can_be_reclaimed(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Expired lease reclaim succeeds"])
    document_id = _post_upload("expired-lease.pdf", pdf_bytes).json()["id"]

    now = datetime.now(timezone.utc)
    with session_factory() as database:
        database.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                status=DocumentStatus.PROCESSING,
                processing_attempt_id=str(uuid.uuid4()),
                processing_started_at=now - timedelta(minutes=10),
                processing_lease_expires_at=now - timedelta(seconds=1),
            )
        )
        database.commit()

    response = _post_process(document_id)
    assert response.status_code == 200
    assert response.json()["status"] == DocumentStatus.PROCESSED.value


def test_old_attempt_cannot_commit_after_reclaim(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session_factory = process_env
    # Disable heartbeat so it cannot re-extend the lease before reclaim.
    monkeypatch.setattr(settings, "processing_lease_renewal_interval_seconds", 0)
    pdf_bytes = _make_pdf(["Old attempt must not overwrite newer chunks"])
    document_id = _post_upload("stale-commit.pdf", pdf_bytes).json()["id"]

    original_extract = document_processing.extract_document_bytes
    held = threading.Event()
    resume = threading.Event()
    stale_result: dict[str, object] = {}

    def _blocking_extract(pdf_bytes_arg: bytes, document_format=DocumentFormat.PDF):  # noqa: ANN001, ANN202
        held.set()
        assert resume.wait(timeout=30)
        return original_extract(pdf_bytes_arg, document_format)

    monkeypatch.setattr(document_processing, "extract_document_bytes", _blocking_extract)

    def _stale_worker() -> None:
        with TestClient(app) as client:
            stale_result["response"] = client.post(f"/documents/{document_id}/process")

    stale_thread = threading.Thread(target=_stale_worker)
    stale_thread.start()
    assert held.wait(timeout=30)

    now = datetime.now(timezone.utc)
    with session_factory() as database:
        database.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(processing_lease_expires_at=now - timedelta(seconds=1))
        )
        database.commit()

    monkeypatch.setattr(
        document_processing,
        "extract_document_bytes",
        original_extract,
    )
    reclaim = _post_process(document_id)
    assert reclaim.status_code == 200
    reclaim_chunk_ids: set[str]
    with session_factory() as database:
        reclaim_chunk_ids = {
            row.id
            for row in database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        }

    resume.set()
    stale_thread.join(timeout=60)
    stale_response = stale_result["response"]
    assert stale_response is not None
    assert getattr(stale_response, "status_code") == 409

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED
        final_ids = {
            row.id
            for row in database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        }
        assert final_ids == reclaim_chunk_ids


def test_old_attempt_cannot_mark_newer_attempt_failed(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session_factory = process_env
    monkeypatch.setattr(settings, "processing_lease_renewal_interval_seconds", 0)
    pdf_bytes = _make_pdf(["Old failure must not clobber newer owner"])
    document_id = _post_upload("stale-failed.pdf", pdf_bytes).json()["id"]

    original_extract = document_processing.extract_document_bytes
    held = threading.Event()
    resume = threading.Event()
    stale_result: dict[str, object] = {}

    def _blocking_then_fail(pdf_bytes_arg: bytes, document_format=DocumentFormat.PDF):  # noqa: ANN001, ANN202
        held.set()
        assert resume.wait(timeout=30)
        raise RuntimeError("stale attempt failing after reclaim")

    monkeypatch.setattr(document_processing, "extract_document_bytes", _blocking_then_fail)

    def _stale_worker() -> None:
        with TestClient(app) as client:
            stale_result["response"] = client.post(f"/documents/{document_id}/process")

    stale_thread = threading.Thread(target=_stale_worker)
    stale_thread.start()
    assert held.wait(timeout=30)

    now = datetime.now(timezone.utc)
    with session_factory() as database:
        database.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(processing_lease_expires_at=now - timedelta(seconds=1))
        )
        database.commit()

    monkeypatch.setattr(document_processing, "extract_document_bytes", original_extract)
    reclaim = _post_process(document_id)
    assert reclaim.status_code == 200

    resume.set()
    stale_thread.join(timeout=60)
    stale_response = stale_result["response"]
    assert stale_response is not None
    assert getattr(stale_response, "status_code") == 500

    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED
        assert document.processing_error is None


def test_heartbeat_renews_active_lease(
    process_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, session_factory = process_env
    monkeypatch.setattr(settings, "processing_lease_seconds", 2)
    monkeypatch.setattr(settings, "processing_lease_renewal_interval_seconds", 0.4)

    pdf_bytes = _make_pdf(["Heartbeat renews lease while working"])
    document_id = _post_upload("heartbeat.pdf", pdf_bytes).json()["id"]

    original_extract = document_processing.extract_document_bytes
    observed: list[datetime] = []

    def _slow_extract(pdf_bytes_arg: bytes, document_format=DocumentFormat.PDF):  # noqa: ANN001, ANN202
        time.sleep(0.5)
        with session_factory() as database:
            document = database.get(Document, document_id)
            assert document is not None
            assert document.processing_lease_expires_at is not None
            observed.append(document.processing_lease_expires_at)
        time.sleep(0.9)
        with session_factory() as database:
            document = database.get(Document, document_id)
            assert document is not None
            assert document.processing_lease_expires_at is not None
            observed.append(document.processing_lease_expires_at)
        return original_extract(pdf_bytes_arg, document_format)

    monkeypatch.setattr(document_processing, "extract_document_bytes", _slow_extract)

    response = _post_process(document_id)
    assert response.status_code == 200
    assert len(observed) == 2
    assert observed[1] > observed[0]


def test_crashed_attempt_becomes_reclaimable_after_expiry(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    """Simulate a crash: PROCESSING + expired lease, no living worker."""
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Crashed worker leaves expired lease"])
    document_id = _post_upload("crash-reclaim.pdf", pdf_bytes).json()["id"]
    assert _post_process(document_id).status_code == 200

    crashed_attempt = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    with session_factory() as database:
        database.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(
                status=DocumentStatus.PROCESSING,
                processing_attempt_id=crashed_attempt,
                processing_started_at=now - timedelta(minutes=30),
                processing_lease_expires_at=now - timedelta(minutes=25),
            )
        )
        database.commit()

    response = _post_process(document_id)
    assert response.status_code == 200
    with session_factory() as database:
        document = database.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.PROCESSED
        assert document.processing_attempt_id is None


def test_unique_constraint_on_document_chunk_index(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Unique constraint document"])
    document_id = _post_upload("unique.pdf", pdf_bytes).json()["id"]
    assert _post_process(document_id).status_code == 200

    with session_factory() as database:
        with pytest.raises(IntegrityError):
            database.add(
                DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=0,
                    page_number=1,
                    text="duplicate index",
                    token_count=2,
                )
            )
            database.commit()
        database.rollback()


def test_foreign_key_cascade_deletes_chunks(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Cascade delete parent document"])
    document_id = _post_upload("cascade.pdf", pdf_bytes).json()["id"]
    assert _post_process(document_id).status_code == 200

    with session_factory() as database:
        assert (
            database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            ).first()
            is not None
        )
        assert database.execute(text("PRAGMA foreign_keys")).scalar() == 1
        database.execute(
            text("DELETE FROM documents WHERE id = :document_id"),
            {"document_id": document_id},
        )
        database.commit()
        assert (
            database.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            ).all()
            == []
        )


def test_extract_endpoint_still_works(
    process_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = process_env
    pdf_bytes = _make_pdf(["Extract remains non-persistent"])
    response = _post_extract("extract.pdf", pdf_bytes)
    assert response.status_code == 200
    assert response.json()["filename"] == "extract.pdf"
    with session_factory() as database:
        assert database.scalars(select(Document)).all() == []


def test_alembic_requires_explicit_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DATABASE_URL_ENV, raising=False)
    alembic_cfg = _alembic_config(Path("unused.db"))
    with pytest.raises(RuntimeError, match=DATABASE_URL_ENV):
        command.upgrade(alembic_cfg, "head")


def test_alembic_upgrade_on_fresh_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "fresh.db"
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{database_path}")
    alembic_cfg = _alembic_config(database_path)

    command.upgrade(alembic_cfg, "head")

    engine = create_engine(f"sqlite:///{database_path}")
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert "documents" in tables
    assert "document_chunks" in tables
    document_columns = {column["name"] for column in inspector.get_columns("documents")}
    assert {
        "tokenizer_encoding",
        "chunk_max_tokens",
        "chunk_overlap_tokens",
        "processing_attempt_id",
        "processing_started_at",
        "processing_lease_expires_at",
    }.issubset(document_columns)
    engine.dispose()


def test_alembic_stamp_baseline_then_upgrade_existing_documents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate an existing documents table, stamp baseline, then upgrade."""
    database_path = tmp_path / "existing.db"
    engine = create_engine(f"sqlite:///{database_path}")
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE documents (
                    id VARCHAR(36) NOT NULL,
                    filename VARCHAR(255) NOT NULL,
                    storage_path TEXT NOT NULL,
                    sha256 VARCHAR(64) NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    total_pages INTEGER,
                    status VARCHAR(10) NOT NULL,
                    processing_error TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                    PRIMARY KEY (id)
                )
                """
            )
        )
        connection.execute(
            text("CREATE INDEX ix_documents_sha256 ON documents (sha256)")
        )
        connection.execute(
            text(
                """
                INSERT INTO documents (
                    id, filename, storage_path, sha256, file_size_bytes, status
                ) VALUES (
                    '11111111-1111-1111-1111-111111111111',
                    'existing.pdf',
                    'data/uploads/11111111-1111-1111-1111-111111111111.pdf',
                    'abc',
                    10,
                    'uploaded'
                )
                """
            )
        )
    engine.dispose()

    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{database_path}")
    alembic_cfg = _alembic_config(database_path)

    command.stamp(alembic_cfg, "0001_baseline")
    command.upgrade(alembic_cfg, "head")

    engine = create_engine(f"sqlite:///{database_path}")
    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())
    assert {"document_chunks", "document_blocks", "chunk_embeddings", "document_chunks_fts"} <= table_names
    document_columns = {column["name"] for column in inspector.get_columns("documents")}
    assert "tokenizer_encoding" in document_columns
    assert "processing_attempt_id" in document_columns
    assert "processing_lease_expires_at" in document_columns
    assert "provenance_version" in document_columns
    assert "extractor_name" in document_columns
    with engine.connect() as connection:
        row = connection.execute(
            text("SELECT filename, status FROM documents WHERE id = :id"),
            {"id": "11111111-1111-1111-1111-111111111111"},
        ).one()
        assert row[0] == "existing.pdf"
        assert row[1] == "uploaded"
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar()
        assert version == "0006_finding_classification"
    engine.dispose()


def test_verify_database_schema_rejects_incomplete_schema(tmp_path: Path) -> None:
    database_path = tmp_path / "incomplete.db"
    engine = create_engine(f"sqlite:///{database_path}")
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE documents (
                    id VARCHAR(36) NOT NULL PRIMARY KEY,
                    filename VARCHAR(255) NOT NULL,
                    storage_path TEXT NOT NULL,
                    sha256 VARCHAR(64) NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    status VARCHAR(10) NOT NULL,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL
                )
                """
            )
        )
    try:
        with pytest.raises(DatabaseSchemaError, match="outdated|missing"):
            verify_database_schema(engine)
    finally:
        engine.dispose()
