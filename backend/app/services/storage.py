"""Persistent local storage for uploaded PDF documents."""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIRECTORY = PROJECT_ROOT / "data" / "uploads"


class StoredFileError(Exception):
    """Base error for stored-file access failures."""


class StoredFileMissingError(StoredFileError):
    """Raised when a stored PDF cannot be found."""


class StoredFilePathError(StoredFileError):
    """Raised when a storage path escapes the upload directory."""


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata returned after successfully storing a file."""

    storage_path: str
    sha256: str
    file_size_bytes: int


def _resolve_upload_path(storage_path: str) -> Path:
    """Resolve a relative storage path and ensure it stays in uploads."""
    candidate = (PROJECT_ROOT / storage_path).resolve()
    allowed_directory = UPLOAD_DIRECTORY.resolve()

    if not candidate.is_relative_to(allowed_directory):
        raise StoredFilePathError("Storage path is outside the upload directory.")
    return candidate


def store_pdf(pdf_bytes: bytes, document_id: str) -> StoredFile:
    """Atomically store a PDF using its server-generated document UUID."""

    if not pdf_bytes:
        raise ValueError("Cannot store an empty PDF.")

    # Validate the UUID to prevent unsafe filenames.
    safe_id = str(uuid.UUID(document_id))

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    destination = UPLOAD_DIRECTORY / f"{safe_id}.pdf"

    if destination.exists():
        raise FileExistsError("A file already exists for this document ID.")

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=UPLOAD_DIRECTORY,
            prefix=f".{safe_id}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(pdf_bytes)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)

    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return StoredFile(
        storage_path=destination.relative_to(PROJECT_ROOT).as_posix(),
        sha256=hashlib.sha256(pdf_bytes).hexdigest(),
        file_size_bytes=len(pdf_bytes),
    )


def read_stored_file(storage_path: str) -> bytes:
    """Read a stored PDF without exposing absolute filesystem paths."""
    candidate = _resolve_upload_path(storage_path)
    if not candidate.is_file():
        raise StoredFileMissingError("Stored PDF file was not found.")
    return candidate.read_bytes()


def delete_stored_file(storage_path: str) -> None:
    """Delete a stored file without allowing paths outside uploads."""
    try:
        candidate = _resolve_upload_path(storage_path)
    except StoredFilePathError as exc:
        raise ValueError(str(exc)) from exc

    if candidate.is_file():
        candidate.unlink()
