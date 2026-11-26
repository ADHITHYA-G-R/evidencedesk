"""Tests for local PDF storage helpers."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from app.services import storage


SAMPLE_PDF_BYTES = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"


@pytest.fixture
def storage_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point storage paths at an isolated temporary project root."""
    project_root = tmp_path / "project"
    upload_directory = project_root / "data" / "uploads"
    upload_directory.mkdir(parents=True)

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", upload_directory)
    return project_root


def _list_temporary_files(upload_directory: Path) -> list[Path]:
    """Return leftover temporary upload artifacts, if any."""
    return sorted(upload_directory.glob(".*.tmp"))


def test_store_pdf_writes_exact_bytes(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())

    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    absolute_path = storage_env / stored.storage_path
    assert absolute_path.is_file()
    assert absolute_path.read_bytes() == SAMPLE_PDF_BYTES


def test_store_pdf_filename_uses_uuid_and_pdf_extension(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())

    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    assert stored.storage_path == f"data/uploads/{document_id}.pdf"
    assert Path(stored.storage_path).suffix == ".pdf"
    assert Path(stored.storage_path).stem == document_id
    assert (storage_env / stored.storage_path).name == f"{document_id}.pdf"


def test_store_pdf_sha256_matches_source_bytes(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())
    expected_hash = hashlib.sha256(SAMPLE_PDF_BYTES).hexdigest()

    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    assert stored.sha256 == expected_hash


def test_store_pdf_reports_correct_file_size(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())

    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    assert stored.file_size_bytes == len(SAMPLE_PDF_BYTES)
    assert (storage_env / stored.storage_path).stat().st_size == len(SAMPLE_PDF_BYTES)


def test_store_pdf_rejects_duplicate_document_id_without_overwrite(
    storage_env: Path,
) -> None:
    document_id = str(uuid.uuid4())
    original_bytes = SAMPLE_PDF_BYTES
    replacement_bytes = SAMPLE_PDF_BYTES + b"\n%altered\n"

    first = storage.store_pdf(original_bytes, document_id)
    absolute_path = storage_env / first.storage_path

    with pytest.raises(FileExistsError, match="already exists"):
        storage.store_pdf(replacement_bytes, document_id)

    assert absolute_path.read_bytes() == original_bytes
    assert _list_temporary_files(storage.UPLOAD_DIRECTORY) == []


def test_store_pdf_rejects_empty_bytes(storage_env: Path) -> None:
    with pytest.raises(ValueError, match="empty PDF"):
        storage.store_pdf(b"", str(uuid.uuid4()))

    assert list(storage.UPLOAD_DIRECTORY.iterdir()) == []


def test_store_pdf_rejects_invalid_uuid(storage_env: Path) -> None:
    with pytest.raises(ValueError):
        storage.store_pdf(SAMPLE_PDF_BYTES, "not-a-valid-uuid")

    assert list(storage.UPLOAD_DIRECTORY.iterdir()) == []


def test_delete_stored_file_removes_pdf(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())
    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)
    absolute_path = storage_env / stored.storage_path
    assert absolute_path.is_file()

    storage.delete_stored_file(stored.storage_path)

    assert not absolute_path.exists()


def test_delete_stored_file_rejects_path_outside_upload_directory(
    storage_env: Path,
) -> None:
    outside_file = storage_env / "secrets.txt"
    outside_file.write_text("do-not-delete", encoding="utf-8")

    with pytest.raises(ValueError, match="outside the upload directory"):
        storage.delete_stored_file("secrets.txt")

    assert outside_file.is_file()
    assert outside_file.read_text(encoding="utf-8") == "do-not-delete"


def test_failed_atomic_write_does_not_leave_temporary_files(
    storage_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = str(uuid.uuid4())
    destination = storage.UPLOAD_DIRECTORY / f"{document_id}.pdf"

    def _failing_replace(source: str | bytes | Path, target: str | bytes | Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(storage.os, "replace", _failing_replace)

    with pytest.raises(OSError, match="simulated replace failure"):
        storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    assert not destination.exists()
    assert _list_temporary_files(storage.UPLOAD_DIRECTORY) == []
    assert list(storage.UPLOAD_DIRECTORY.iterdir()) == []


def test_read_stored_file_returns_original_bytes(storage_env: Path) -> None:
    document_id = str(uuid.uuid4())
    stored = storage.store_pdf(SAMPLE_PDF_BYTES, document_id)

    assert storage.read_stored_file(stored.storage_path) == SAMPLE_PDF_BYTES


def test_read_stored_file_rejects_path_outside_upload_directory(
    storage_env: Path,
) -> None:
    outside_file = storage_env / "secrets.txt"
    outside_file.write_bytes(b"secret")

    with pytest.raises(storage.StoredFilePathError, match="outside the upload directory"):
        storage.read_stored_file("secrets.txt")


def test_read_stored_file_missing_file_raises(storage_env: Path) -> None:
    missing_path = f"data/uploads/{uuid.uuid4()}.pdf"

    with pytest.raises(storage.StoredFileMissingError, match="not found"):
        storage.read_stored_file(missing_path)


def test_read_stored_file_rejects_symlink_escape(storage_env: Path) -> None:
    """Symlinks that resolve outside uploads must be rejected when supported."""
    outside = storage_env / "outside-secret.pdf"
    outside.write_bytes(SAMPLE_PDF_BYTES)
    link_name = f"{uuid.uuid4()}.pdf"
    link_path = storage.UPLOAD_DIRECTORY / link_name

    try:
        link_path.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks are not available on this platform: {exc}")

    relative = link_path.relative_to(storage.PROJECT_ROOT).as_posix()
    with pytest.raises(storage.StoredFilePathError, match="outside the upload directory"):
        storage.read_stored_file(relative)
