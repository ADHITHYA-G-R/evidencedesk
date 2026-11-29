"""Tests for POST /documents persistent ingestion."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterator
from pathlib import Path

import anyio
import pymupdf
import pytest
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import settings
from app.db.base import Base
from app.db.models.document import Document, DocumentStatus
from app.db.session import configure_sqlite_engine, get_db
from app.main import app
from app.services import document_ingestion
from app.services import storage


def _make_pdf(page_texts: list[str | None]) -> bytes:
    """Build an in-memory PDF for upload tests."""
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            if text is not None:
                page.insert_text((72, 72), text)
        return document.tobytes()
    finally:
        document.close()


@pytest.fixture
def ingestion_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Path, sessionmaker[Session]]]:
    """Isolate uploads and SQLite for document ingestion tests."""
    project_root = tmp_path / "project"
    upload_directory = project_root / "data" / "uploads"
    upload_directory.mkdir(parents=True)
    database_path = project_root / "data" / "test_evidencedesk.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", upload_directory)

    engine = configure_sqlite_engine(
        create_engine(
            f"sqlite:///{database_path}",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    )
    testing_session_local = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )
    Base.metadata.create_all(bind=engine)

    def _override_get_db() -> Iterator[Session]:
        database = testing_session_local()
        try:
            yield database
        finally:
            database.close()

    app.dependency_overrides[get_db] = _override_get_db

    try:
        yield project_root, testing_session_local
    finally:
        app.dependency_overrides.pop(get_db, None)
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _post_upload(
    filename: str | None,
    content: bytes,
    content_type: str = "application/pdf",
) -> Response:
    """POST multipart form data to the persistent upload endpoint."""

    async def _request() -> Response:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/documents",
                files={"file": (filename, content, content_type)},
            )

    return anyio.run(_request)


def _post_extract(
    filename: str | None,
    content: bytes,
    content_type: str = "application/pdf",
) -> Response:
    """POST multipart form data to the existing extract endpoint."""

    async def _request() -> Response:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/documents/extract",
                files={"file": (filename, content, content_type)},
            )

    return anyio.run(_request)


def test_upload_document_success(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, _ = ingestion_env
    pdf_bytes = _make_pdf(["Persistent upload page one", "Page two"])

    response = _post_upload("agreement.pdf", pdf_bytes)

    assert response.status_code == 201
    payload = response.json()
    document_id = payload["id"]
    assert uuid.UUID(document_id)
    assert payload["filename"] == "agreement.pdf"
    assert payload["storage_path"] == f"data/uploads/{document_id}.pdf"
    assert not Path(payload["storage_path"]).is_absolute()
    assert payload["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert payload["file_size_bytes"] == len(pdf_bytes)
    assert payload["total_pages"] == 2
    assert payload["status"] == DocumentStatus.UPLOADED.value
    assert "created_at" in payload
    assert "updated_at" in payload

    stored_file = project_root / payload["storage_path"]
    assert stored_file.is_file()
    assert stored_file.read_bytes() == pdf_bytes


def test_upload_document_persists_database_metadata(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    _, session_factory = ingestion_env
    pdf_bytes = _make_pdf(["Database metadata check"])

    response = _post_upload("minutes.pdf", pdf_bytes)
    assert response.status_code == 201
    payload = response.json()

    with session_factory() as database:
        document = database.get(Document, payload["id"])
        assert document is not None
        assert document.filename == "minutes.pdf"
        assert document.storage_path == payload["storage_path"]
        assert document.sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert document.file_size_bytes == len(pdf_bytes)
        assert document.total_pages == 1
        assert document.status == DocumentStatus.UPLOADED


def test_upload_rejects_invalid_pdf(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = ingestion_env

    response = _post_upload("fake.pdf", b"this is not a pdf")

    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]
    assert list((project_root / "data" / "uploads").iterdir()) == []

    with session_factory() as database:
        assert database.scalars(select(Document)).all() == []


def test_upload_rejects_oversized_file(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = ingestion_env
    oversized = b"%PDF-1.4\n" + (b"x" * settings.max_upload_bytes)

    response = _post_upload("huge.pdf", oversized)

    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"]
    assert list((project_root / "data" / "uploads").iterdir()) == []

    with session_factory() as database:
        assert database.scalars(select(Document)).all() == []


def test_database_failure_cleans_up_stored_file(
    ingestion_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root, session_factory = ingestion_env
    pdf_bytes = _make_pdf(["Cleanup after database failure"])
    upload_directory = project_root / "data" / "uploads"

    def _failing_commit(self: Session) -> None:
        raise RuntimeError("simulated database commit failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)

    response = _post_upload("cleanup.pdf", pdf_bytes)

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to persist the uploaded document."
    assert list(upload_directory.iterdir()) == []

    with session_factory() as database:
        assert database.scalars(select(Document)).all() == []


def test_extract_endpoint_remains_functional(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = ingestion_env
    pdf_bytes = _make_pdf(["Extract without persistence"])

    response = _post_extract("extract-only.pdf", pdf_bytes)

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "extract-only.pdf"
    assert payload["total_pages"] == 1
    assert "Extract without persistence" in payload["pages"][0]["text"]
    assert list((project_root / "data" / "uploads").iterdir()) == []

    with session_factory() as database:
        assert database.scalars(select(Document)).all() == []


def test_multiple_documents_upload_independently(
    ingestion_env: tuple[Path, sessionmaker[Session]],
) -> None:
    project_root, session_factory = ingestion_env
    first_pdf = _make_pdf(["First independent document"])
    second_pdf = _make_pdf(["Second independent document", "Extra page"])

    first = _post_upload("first.pdf", first_pdf)
    second = _post_upload("second.pdf", second_pdf)

    assert first.status_code == 201
    assert second.status_code == 201

    first_payload = first.json()
    second_payload = second.json()
    assert first_payload["id"] != second_payload["id"]
    assert first_payload["sha256"] != second_payload["sha256"]
    assert first_payload["total_pages"] == 1
    assert second_payload["total_pages"] == 2

    first_path = project_root / first_payload["storage_path"]
    second_path = project_root / second_payload["storage_path"]
    assert first_path.is_file()
    assert second_path.is_file()
    assert first_path.read_bytes() == first_pdf
    assert second_path.read_bytes() == second_pdf

    with session_factory() as database:
        documents = database.scalars(select(Document).order_by(Document.filename)).all()
        assert len(documents) == 2
        assert {document.id for document in documents} == {
            first_payload["id"],
            second_payload["id"],
        }


def test_ingest_service_deletes_only_new_file_on_db_failure(
    ingestion_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure cleanup targets the newly stored path, not unrelated files."""
    project_root, session_factory = ingestion_env
    existing_id = str(uuid.uuid4())
    existing = storage.store_pdf(_make_pdf(["Already stored"]), existing_id)
    existing_path = project_root / existing.storage_path
    assert existing_path.is_file()

    deleted_paths: list[str] = []
    original_delete = storage.delete_stored_file

    def _tracking_delete(storage_path: str) -> None:
        deleted_paths.append(storage_path)
        original_delete(storage_path)

    monkeypatch.setattr(document_ingestion, "delete_stored_file", _tracking_delete)

    def _failing_commit(self: Session) -> None:
        raise RuntimeError("simulated database commit failure")

    monkeypatch.setattr(Session, "commit", _failing_commit)

    with session_factory() as database:
        with pytest.raises(RuntimeError, match="simulated database commit failure"):
            document_ingestion.ingest_uploaded_pdf(
                database,
                pdf_bytes=_make_pdf(["New failing ingest"]),
                filename="new.pdf",
            )

    assert existing_path.is_file()
    assert len(deleted_paths) == 1
    assert deleted_paths[0] != existing.storage_path
    assert not (project_root / deleted_paths[0]).exists()


def test_refresh_failure_does_not_delete_committed_document(
    ingestion_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a successful commit, refresh failures must not remove the PDF."""
    project_root, session_factory = ingestion_env
    pdf_bytes = _make_pdf(["Committed before refresh failure"])

    def _failing_refresh(self: Session, instance: object) -> None:
        raise RuntimeError("simulated refresh failure")

    monkeypatch.setattr(Session, "refresh", _failing_refresh)

    response = _post_upload("refresh-fail.pdf", pdf_bytes)

    assert response.status_code == 500
    assert response.json()["detail"] == "Unable to persist the uploaded document."

    with session_factory() as database:
        documents = database.scalars(select(Document)).all()
        assert len(documents) == 1
        document = documents[0]
        stored_path = project_root / document.storage_path
        assert stored_path.is_file()
        assert stored_path.read_bytes() == pdf_bytes


def test_cleanup_failure_is_logged_after_db_failure(
    ingestion_env: tuple[Path, sessionmaker[Session]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_bytes = _make_pdf(["Cleanup logging check"])
    logged: list[str] = []
    deleted_paths: list[str] = []

    def _failing_commit(self: Session) -> None:
        raise RuntimeError("simulated database commit failure")

    def _failing_delete(storage_path: str) -> None:
        deleted_paths.append(storage_path)
        raise OSError(f"simulated delete failure for {storage_path}")

    def _capture_exception(msg, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        logged.append(msg % args if args else str(msg))

    monkeypatch.setattr(Session, "commit", _failing_commit)
    monkeypatch.setattr(document_ingestion, "delete_stored_file", _failing_delete)
    monkeypatch.setattr(document_ingestion.logger, "exception", _capture_exception)

    response = _post_upload("cleanup-log.pdf", pdf_bytes)

    assert response.status_code == 500
    assert deleted_paths
    assert any(
        "Failed to delete stored PDF after database registration failure" in message
        or "Database registration failed after storing PDF" in message
        for message in logged
    )
