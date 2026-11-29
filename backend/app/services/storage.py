"""Persistent local storage for uploaded documents.

Files are named ``<document uuid>.<format extension>`` inside
``UPLOAD_DIRECTORY`` (``EVIDENCEDESK_UPLOAD_DIR`` or ``<project root>/data/uploads``).
Stored paths are relative to the project root when the upload directory lies
inside it, otherwise absolute; every read and delete re-checks that the
resolved path stays inside ``UPLOAD_DIRECTORY``.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.core.config import settings
from app.core.config_diagnostics import resolve_project_path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
UPLOAD_DIRECTORY = (
    resolve_project_path(settings.upload_dir)
    if settings.upload_dir
    else PROJECT_ROOT / "data" / "uploads"
)

_EXTENSION_PATTERN = re.compile(r"^[a-z0-9]{1,8}$")


class StoredFileError(Exception):
    """Base error for stored-file access failures."""


class StoredFileMissingError(StoredFileError):
    """Raised when a stored file cannot be found."""


class StoredFilePathError(StoredFileError):
    """Raised when a storage path escapes the upload directory."""


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata returned after successfully storing a file."""

    storage_path: str
    sha256: str
    file_size_bytes: int


def _resolve_upload_path(storage_path: str) -> Path:
    """Resolve a stored path and ensure it stays in the upload directory."""
    candidate = (PROJECT_ROOT / storage_path).resolve()
    allowed_directory = UPLOAD_DIRECTORY.resolve()

    if not candidate.is_relative_to(allowed_directory):
        raise StoredFilePathError("Storage path is outside the upload directory.")
    return candidate


def _storage_path_for(destination: Path) -> str:
    resolved = destination.resolve()
    root = PROJECT_ROOT.resolve()
    if resolved.is_relative_to(root):
        return resolved.relative_to(root).as_posix()
    return resolved.as_posix()


def store_document(data: bytes, document_id: str, extension: str) -> StoredFile:
    """Atomically store a document using its server-generated UUID and format extension."""
    if not data:
        raise ValueError("Cannot store an empty document.")
    if not _EXTENSION_PATTERN.match(extension):
        raise ValueError("Invalid storage extension.")

    safe_id = str(uuid.UUID(document_id))

    UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIRECTORY / f"{safe_id}.{extension}"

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
            temporary_file.write(data)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, destination)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise

    return StoredFile(
        storage_path=_storage_path_for(destination),
        sha256=hashlib.sha256(data).hexdigest(),
        file_size_bytes=len(data),
    )


def store_pdf(pdf_bytes: bytes, document_id: str) -> StoredFile:
    """Atomically store a PDF using its server-generated document UUID."""
    if not pdf_bytes:
        raise ValueError("Cannot store an empty PDF.")
    return store_document(pdf_bytes, document_id, "pdf")


def read_stored_file(storage_path: str) -> bytes:
    """Read a stored file without exposing absolute filesystem paths."""
    candidate = _resolve_upload_path(storage_path)
    if not candidate.is_file():
        raise StoredFileMissingError("Stored document file was not found.")
    return candidate.read_bytes()


def delete_stored_file(storage_path: str) -> None:
    """Delete a stored file without allowing paths outside uploads."""
    try:
        candidate = _resolve_upload_path(storage_path)
    except StoredFilePathError as exc:
        raise ValueError(str(exc)) from exc

    if candidate.is_file():
        candidate.unlink()
