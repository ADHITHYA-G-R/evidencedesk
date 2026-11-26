"""Database URL resolution shared by the FastAPI runtime and Alembic.

SQLite URL semantics this module relies on (verified against SQLAlchemy's
pysqlite dialect and SQLite itself):

- Without ``uri=true`` the database part is an ordinary file name and every
  other query argument is ignored by the driver, so ``?mode=memory`` alone does
  *not* make a database in-memory; it still opens a real file.
- With ``uri=true`` SQLAlchemy appends the remaining query arguments to the
  database part (``file:name?mode=memory``) and SQLite interprets the string
  only if it starts with ``file:``. A name without that prefix is a plain file
  name, and appended arguments become part of the file name itself.
- In a ``file:`` URI the path may be preceded by ``//authority`` (empty or
  ``localhost`` only), is percent-decoded, and ends at ``?`` or ``#``. A
  relative path resolves against the working directory.
- A URI is in-memory when its decoded path is ``:memory:`` or it carries
  ``mode=memory``.
- ``make_url`` percent-decodes the database part once and SQLite decodes it
  again, so a literal ``%`` or ``#`` in a path must be written double-encoded
  (``%2525``, ``%2523``); a single-encoded one is rejected as ambiguous.
  Spaces may be written raw or as ``%20``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePath
from urllib.parse import quote, unquote_to_bytes

from sqlalchemy import util as sa_util
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError

from app.core.config import PROJECT_ROOT, Settings

DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "evidencedesk.db"
DATABASE_URL_ENV = "EVIDENCEDESK_DATABASE_URL"

# Query arguments consumed by the pysqlite driver itself; everything else is a
# SQLite URI argument (mode, cache, vfs, ...).
_PYSQLITE_QUERY_KEYS = frozenset(
    {
        "uri",
        "timeout",
        "isolation_level",
        "detect_types",
        "check_same_thread",
        "cached_statements",
    }
)
_FILE_URI_PREFIX = "file:"
_MALFORMED_PERCENT_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_WINDOWS_URI_DRIVE_PATH = re.compile(r"^/[A-Za-z]:")
_WINDOWS_DRIVE_PATH = re.compile(r"^[A-Za-z]:")
_UNSAFE_URI_ARGUMENT_CHARACTERS = ("&", "#", "%")


class DatabaseUrlError(RuntimeError):
    """Raised when a database URL is missing or unusable.

    Messages never include the supplied URL, which may contain credentials.
    """


def _uri_flag(url: URL) -> bool:
    """Return whether ``uri=true`` is set; raise ValueError if ambiguous."""
    value = url.query.get("uri")
    if value is None:
        return False
    if not isinstance(value, str):
        raise ValueError("uri given more than once")
    return bool(sa_util.asbool(value))


def _uri_enabled(url: URL) -> bool:
    try:
        return _uri_flag(url)
    except ValueError:
        return False


def _split_file_uri(database: str) -> tuple[str, str]:
    """Split ``file:[//authority]path`` into ``(authority, raw_path)``."""
    rest = database[len(_FILE_URI_PREFIX) :]
    authority = ""
    if rest.startswith("//"):
        rest = rest[2:]
        slash = rest.find("/")
        if slash == -1:
            authority, rest = rest, ""
        else:
            authority, rest = rest[:slash], rest[slash:]
    return authority, rest


def _decode_uri_path(raw_path: str) -> str:
    """Percent-decode a URI path; raise ValueError if it is malformed."""
    if "#" in raw_path or "?" in raw_path:
        raise ValueError("unescaped URI delimiter in path")
    if _MALFORMED_PERCENT_ESCAPE.search(raw_path):
        raise ValueError("malformed percent escape")
    decoded = unquote_to_bytes(raw_path).decode("utf-8")
    if "\x00" in decoded:
        raise ValueError("NUL in path")
    if "\ufffd" in decoded:
        # SQLAlchemy replaces invalid UTF-8 escapes with U+FFFD when it parses
        # the URL, so the real destination would differ from what was written.
        raise ValueError("lossy character in path")
    return decoded


def is_sqlite_memory_url(url: URL) -> bool:
    """Return True only for SQLite databases that genuinely live in memory.

    Recognized forms: ``sqlite://``, ``sqlite:///:memory:``, and, only when
    ``uri=true`` is set, ``file:`` URIs whose path is ``:memory:`` or that
    carry ``mode=memory``. ``mode=memory`` without ``uri=true`` is ignored by
    SQLite, so such a URL is file-backed.
    """
    if url.get_backend_name() != "sqlite":
        return False
    database = url.database or ""
    if not _uri_enabled(url):
        return database in ("", ":memory:")
    if not database.startswith(_FILE_URI_PREFIX):
        return database == ":memory:"
    if url.query.get("mode") == "memory":
        return True
    authority, raw_path = _split_file_uri(database)
    try:
        return authority == "" and _decode_uri_path(raw_path) == ":memory:"
    except ValueError:
        return False


def _normalize_plain_path(url: URL, source: str) -> URL:
    database_path = Path(url.database or "")
    if not database_path.is_absolute():
        raise DatabaseUrlError(
            f"{source} must use an absolute SQLite file path, for example "
            "sqlite:///D:/EvidenceDesk/data/evidencedesk.db. Relative paths "
            "are rejected because they depend on the current working directory."
        )
    return url.set(database=os.path.normpath(str(database_path)))


def _normalize_file_uri(url: URL, source: str) -> URL:
    """Validate a file-backed ``file:`` URI and rewrite it canonically.

    The destination must be an unambiguous absolute path. The result is
    ``file://`` plus the normalized, percent-encoded path, so equivalent
    spellings (raw spaces, ``%20``, ``file:/``, ``localhost``) normalize alike.
    """
    authority, raw_path = _split_file_uri(url.database or "")
    if authority not in ("", "localhost"):
        raise DatabaseUrlError(
            f"{source} uses a SQLite file URI with an unsupported host; only "
            "an empty host or 'localhost' is allowed."
        )
    try:
        decoded = _decode_uri_path(raw_path)
    except ValueError:
        raise DatabaseUrlError(
            f"{source} contains a malformed SQLite file URI path (invalid "
            "percent-encoding, '#', or unusable characters)."
        ) from None

    if os.name == "nt" and _WINDOWS_URI_DRIVE_PATH.match(decoded):
        decoded = decoded[1:]  # file:///D:/x -> D:/x, as SQLite does on Windows
    if not decoded or not Path(decoded).is_absolute():
        raise DatabaseUrlError(
            f"{source} must use an absolute path in its SQLite file URI, for "
            "example sqlite:///file:///D:/EvidenceDesk/data/evidencedesk.db"
            "?uri=true. Relative paths are rejected because they depend on "
            "the current working directory."
        )

    posix_path = PurePath(os.path.normpath(decoded)).as_posix()
    if _WINDOWS_DRIVE_PATH.match(posix_path):
        posix_path = "/" + posix_path
    return url.set(database="file://" + quote(posix_path, safe="/:"))


def normalize_database_url(raw_url: str, *, source: str = DATABASE_URL_ENV) -> URL:
    """Parse ``raw_url`` and normalize SQLite file paths.

    SQLite file paths, including those inside ``file:`` URIs, must be absolute:
    a relative path would resolve against whichever working directory uvicorn
    or Alembic happened to start in, so the application and migrations could
    silently target different files. Forms that cannot be interpreted
    unambiguously are rejected rather than guessed. Messages never echo the
    URL.
    """
    candidate = raw_url.strip()
    if not candidate:
        raise DatabaseUrlError(f"{source} is empty.")
    try:
        url = make_url(candidate)
    except (ArgumentError, ValueError, TypeError):
        raise DatabaseUrlError(
            f"{source} is not a valid SQLAlchemy database URL."
        ) from None

    if url.get_backend_name() != "sqlite":
        return url

    if any(not isinstance(value, str) for value in url.query.values()):
        raise DatabaseUrlError(
            f"{source} repeats a query argument; each SQLite URL argument "
            "may be given only once."
        )
    try:
        uri_enabled = _uri_flag(url)
    except ValueError:
        raise DatabaseUrlError(
            f"{source} has an invalid 'uri' argument; use uri=true or uri=false."
        ) from None
    uri_arguments = {
        key: value
        for key, value in url.query.items()
        if key not in _PYSQLITE_QUERY_KEYS
    }

    if not uri_enabled:
        if uri_arguments:
            raise DatabaseUrlError(
                f"{source} has SQLite URI arguments ({', '.join(sorted(uri_arguments))}) "
                "without uri=true; SQLite would ignore them and open a regular "
                "file instead."
            )
        if is_sqlite_memory_url(url):
            return url
        return _normalize_plain_path(url, source)

    database = url.database
    if not database:
        raise DatabaseUrlError(f"{source} enables uri=true but names no database.")
    if not database.startswith(_FILE_URI_PREFIX):
        if uri_arguments:
            raise DatabaseUrlError(
                f"{source} has SQLite URI arguments ({', '.join(sorted(uri_arguments))}) "
                "but the database name does not start with 'file:'; they would "
                "become part of the file name."
            )
        if is_sqlite_memory_url(url):
            return url
        return _normalize_plain_path(url, source)

    for key, value in uri_arguments.items():
        if any(char in key or char in value for char in _UNSAFE_URI_ARGUMENT_CHARACTERS):
            raise DatabaseUrlError(
                f"{source} has a SQLite URI argument containing characters "
                "that cannot be passed through unambiguously."
            )
    if is_sqlite_memory_url(url):
        return url
    return _normalize_file_uri(url, source)


def default_database_url() -> URL:
    """Project-root development database, independent of the working directory."""
    return URL.create("sqlite", database=str(DEFAULT_DATABASE_PATH))


def get_database_url(app_settings: Settings) -> URL:
    """Resolve the runtime database URL.

    Precedence: ``EVIDENCEDESK_DATABASE_URL`` (process environment, then the
    project-root .env) when non-blank, otherwise the development default.
    """
    raw_url = app_settings.database_url
    if raw_url is not None and raw_url.strip():
        return normalize_database_url(raw_url)
    return default_database_url()


def require_explicit_database_url(environ: Mapping[str, str] | None = None) -> URL:
    """Resolve the URL for Alembic, which never falls back to a default.

    Reads only the process environment: a .env file is deliberately ignored so
    a migration target is always chosen explicitly.
    """
    env = os.environ if environ is None else environ
    raw_url = env.get(DATABASE_URL_ENV, "")
    if not raw_url.strip():
        raise DatabaseUrlError(
            f"{DATABASE_URL_ENV} must be set for Alembic operations. "
            "Refusing to use a default database path so local data/"
            "evidencedesk.db cannot be migrated accidentally. Example:\n"
            f"  set {DATABASE_URL_ENV}=sqlite:///D:/path/to/temp.db\n"
            "  alembic upgrade head"
        )
    return normalize_database_url(raw_url)


def describe_database_url(url: URL) -> str:
    """Return a log-safe label that omits usernames and passwords."""
    backend = url.get_backend_name()
    if is_sqlite_memory_url(url):
        return "sqlite (in-memory)"
    if backend == "sqlite":
        return f"sqlite file '{url.database}'"
    return f"{backend} database '{url.database or ''}' on host '{url.host or 'local'}'"
