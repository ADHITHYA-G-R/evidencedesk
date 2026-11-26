"""Shared pytest fixtures for EvidenceDesk backend tests.

Isolation is established at import time of this file, before any ``app``
module is imported, because ``app.core.config`` and ``app.db.session`` build
global settings and the runtime engine as a side effect of being imported:

1. Application-specific environment variables are removed (and only those:
   the names of the ``Settings`` fields plus anything starting with
   ``EVIDENCEDESK_``), so a developer's shell cannot change lease durations,
   chunk sizes, busy timeouts or the database URL for the test run.
2. The project-root ``.env`` is not read for ``app`` settings classes. This is
   done by defaulting the public ``_env_file`` argument to ``None``; tests can
   still pass ``_env_file=...`` explicitly, and ``monkeypatch.setenv`` still
   reaches ``Settings()`` normally.
3. The runtime database URL is pointed at an empty temporary guard database,
   so code that forgets a test override can never reach the live database.
"""

from __future__ import annotations

import functools
import os
import shutil
import tempfile
from pathlib import Path

# Environment variable names read by app.core.config.Settings. A test
# (test_test_isolation.py) fails if a Settings field is missing from this list.
APPLICATION_ENVIRONMENT_NAMES = (
    "APP_NAME",
    "APP_VERSION",
    "DEBUG",
    "MAX_UPLOAD_BYTES",
    "CHUNK_MAX_TOKENS",
    "CHUNK_OVERLAP_TOKENS",
    "TOKENIZER_ENCODING",
    "PROCESSING_LEASE_SECONDS",
    "PROCESSING_LEASE_RENEWAL_INTERVAL_SECONDS",
    "EVIDENCEDESK_DATABASE_URL",
    "SQLITE_BUSY_TIMEOUT_SECONDS",
)


def _clear_application_environment() -> None:
    names = {name.upper() for name in APPLICATION_ENVIRONMENT_NAMES}
    for key in list(os.environ):
        upper = key.upper()
        if upper in names or upper.startswith("EVIDENCEDESK_"):
            del os.environ[key]


_clear_application_environment()

_TEST_DATABASE_DIRECTORY = Path(tempfile.mkdtemp(prefix="evidencedesk-tests-"))
_TEST_RUNTIME_DATABASE_PATH = _TEST_DATABASE_DIRECTORY / "runtime-guard.db"
os.environ["EVIDENCEDESK_DATABASE_URL"] = f"sqlite:///{_TEST_RUNTIME_DATABASE_PATH}"

from pydantic_settings import BaseSettings  # noqa: E402

_original_settings_init = BaseSettings.__init__


@functools.wraps(_original_settings_init)
def _settings_init_without_project_dotenv(self, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
    if any(cls.__module__ == "app.core.config" for cls in type(self).__mro__):
        kwargs.setdefault("_env_file", None)
    _original_settings_init(self, *args, **kwargs)


BaseSettings.__init__ = _settings_init_without_project_dotenv

import pytest  # noqa: E402

from app import main as app_main  # noqa: E402
from app.db import init_db  # noqa: E402
from app.db import session as db_session  # noqa: E402


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    db_session.engine.dispose()
    BaseSettings.__init__ = _original_settings_init
    shutil.rmtree(_TEST_DATABASE_DIRECTORY, ignore_errors=True)


@pytest.fixture
def runtime_guard_database_path() -> Path:
    """Path the import-time runtime engine targets during the test run."""
    return _TEST_RUNTIME_DATABASE_PATH


@pytest.fixture
def application_environment_names() -> tuple[str, ...]:
    """Environment variable names cleared before the application is imported."""
    return APPLICATION_ENVIRONMENT_NAMES


@pytest.fixture(autouse=True)
def _disable_startup_schema_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent app lifespan from verifying or touching the real local database.

    Tests build isolated schemas via SQLAlchemy metadata or Alembic against
    temporary databases. Startup schema verification remains covered by unit
    tests that call ``verify_database_schema`` directly.
    """
    monkeypatch.setattr(init_db, "initialize_database", lambda: None)
    monkeypatch.setattr(app_main, "initialize_database", lambda: None)
