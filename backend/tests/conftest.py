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
4. External model access is denied by default, in this process and in every
   subprocess that inherits its environment: ``EVIDENCEDESK_ENV_FILE=none``
   stops the project ``.env`` (which may hold a real provider key) from being
   read, and ``EVIDENCEDESK_BLOCK_PAID_REQUESTS=1`` makes provider HTTP clients
   fail before sending. Tests that need a provider inject a mock transport.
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
    "RETRIEVAL_DEFAULT_TOP_K",
    "RETRIEVAL_LEXICAL_TOP_K",
    "RETRIEVAL_SEMANTIC_TOP_K",
    "RETRIEVAL_RRF_K",
    "RETRIEVAL_MAX_CHUNKS_PER_DOCUMENT",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_BASE_URL",
    "EVIDENCEDESK_EMBEDDING_API_KEY",
    "EMBEDDING_MODEL",
    "EMBEDDING_MODEL_VERSION",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_TIMEOUT_SECONDS",
    "EMBEDDING_BATCH_SIZE",
    "ONNX_EMBEDDING_MODEL_DIR",
    "ONNX_EMBEDDING_MAX_LENGTH",
    "LLM_PROVIDER",
    "LLM_BASE_URL",
    "EVIDENCEDESK_LLM_API_KEY",
    "LLM_MODEL",
    "LLM_TIMEOUT_SECONDS",
    "LLM_TEMPERATURE",
    "LLM_MAX_OUTPUT_TOKENS",
    "LLM_MAX_CONTEXT_CHUNKS",
    "QA_CONTEXT_STRATEGY",
    "QA_CONTEXT_MIN_PASSAGES",
    "QA_CONTEXT_TOKEN_BUDGET",
    "QA_CONTEXT_RELATIVE_FLOOR",
    "QA_CONTEXT_SEMANTIC_MARGIN",
    "LLM_MAX_RETRIES",
    "LLM_RETRY_MAX_WAIT_SECONDS",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_VERSION",
    "ANTHROPIC_WORKSPACE_ID",
    "ANTHROPIC_EFFORT",
    "ANTHROPIC_THINKING",
    "ANTHROPIC_THINKING_HEADROOM_TOKENS",
    "ANTHROPIC_STRUCTURED_OUTPUTS",
    "EVIDENCEDESK_UPLOAD_DIR",
    "AUTH_SESSION_HOURS",
    "AUTH_MAX_FAILED_LOGINS",
    "AUTH_LOCKOUT_SECONDS",
    "INVESTIGATION_MAX_QUERIES",
    "INVESTIGATION_MAX_EVIDENCE_CHUNKS",
    "INVESTIGATION_MAX_FINDINGS",
    "INVESTIGATION_LLM_MAX_OUTPUT_TOKENS",
    "CORS_ALLOW_ORIGINS",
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
os.environ["EVIDENCEDESK_ENV_FILE"] = "none"
os.environ["EVIDENCEDESK_BLOCK_PAID_REQUESTS"] = "1"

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
from app.api.deps import get_current_principal  # noqa: E402
from app.db import init_db  # noqa: E402
from app.db import session as db_session  # noqa: E402
from app.services.access import Principal  # noqa: E402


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


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "real_auth: exercise real bearer-session authentication instead of the default "
        "test administrator principal.",
    )


TEST_ADMIN_PRINCIPAL = Principal(user_id=None, username="test-admin", role="admin")


@pytest.fixture(autouse=True)
def _default_test_principal(request: pytest.FixtureRequest):  # noqa: ANN201
    """Authenticate API calls as an administrator unless a test opts into real auth.

    Tests written before authentication existed exercise document, retrieval and
    QA behaviour, not authorization; access-control tests use ``real_auth``.
    """
    if request.node.get_closest_marker("real_auth") is not None:
        yield
        return
    app_main.app.dependency_overrides[get_current_principal] = lambda: TEST_ADMIN_PRINCIPAL
    try:
        yield
    finally:
        app_main.app.dependency_overrides.pop(get_current_principal, None)
