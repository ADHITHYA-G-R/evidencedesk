"""Database URL resolution shared by the FastAPI runtime and Alembic."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.core.config import DOTENV_PATH, Settings, resolve_env_file
from app.db import session as db_session
from app.db.init_db import verify_database_schema
from app.db.session import create_database_engine
from app.db.url import (
    DATABASE_URL_ENV,
    DEFAULT_DATABASE_PATH,
    PROJECT_ROOT,
    DatabaseUrlError,
    describe_database_url,
    get_database_url,
    is_sqlite_memory_url,
    normalize_database_url,
    require_explicit_database_url,
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
LIVE_DATABASE_PATH = PROJECT_ROOT / "data" / "evidencedesk.db"


def _settings() -> Settings:
    """Settings from the process environment only, ignoring any .env file."""
    return Settings(_env_file=None)


def _alembic_config() -> Config:
    alembic_cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    return alembic_cfg


def test_explicit_database_url_is_honored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "explicit.db"
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{database_path}")

    url = get_database_url(_settings())

    assert url.get_backend_name() == "sqlite"
    assert Path(url.database) == database_path


def test_default_database_url_is_independent_of_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DATABASE_URL_ENV, raising=False)
    assert DEFAULT_DATABASE_PATH == PROJECT_ROOT / "data" / "evidencedesk.db"
    assert DEFAULT_DATABASE_PATH.is_absolute()

    resolved = set()
    for working_directory in (tmp_path, BACKEND_ROOT, PROJECT_ROOT):
        monkeypatch.chdir(working_directory)
        resolved.add(get_database_url(_settings()).database)

    assert resolved == {str(DEFAULT_DATABASE_PATH)}


def test_blank_database_url_falls_back_to_development_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DATABASE_URL_ENV, "   ")
    assert get_database_url(_settings()).database == str(DEFAULT_DATABASE_PATH)


@pytest.mark.parametrize("separator_style", ["native", "forward_slash"])
def test_path_with_spaces_is_supported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    separator_style: str,
) -> None:
    database_path = tmp_path / "folder with spaces" / "evidence desk.db"
    database_path.parent.mkdir()
    raw_path = str(database_path) if separator_style == "native" else database_path.as_posix()
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{raw_path}")

    url = get_database_url(_settings())
    assert Path(url.database) == database_path

    engine = create_database_engine(url)
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE ping (id INTEGER PRIMARY KEY)"))
            connection.execute(text("INSERT INTO ping (id) VALUES (1)"))
        with engine.connect() as connection:
            assert connection.execute(text("SELECT id FROM ping")).scalar() == 1
    finally:
        engine.dispose()
    assert database_path.is_file()


def test_relative_sqlite_path_is_rejected_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DATABASE_URL_ENV, "sqlite:///relative/secret-name.db")

    with pytest.raises(DatabaseUrlError) as excinfo:
        get_database_url(_settings())

    message = str(excinfo.value)
    assert "absolute" in message
    assert "secret-name" not in message
    assert excinfo.value.__cause__ is None


def test_invalid_url_is_rejected_without_echoing_credentials() -> None:
    with pytest.raises(DatabaseUrlError) as excinfo:
        normalize_database_url("::not-a-url::s3cr3t-password")

    assert "s3cr3t" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


@pytest.mark.parametrize("raw_url", ["sqlite://", "sqlite:///:memory:"])
def test_in_memory_urls_pass_through(raw_url: str) -> None:
    url = normalize_database_url(raw_url)
    assert is_sqlite_memory_url(url)
    assert describe_database_url(url) == "sqlite (in-memory)"


def test_postgresql_url_passes_through_and_is_described_safely() -> None:
    url = normalize_database_url(
        "postgresql+psycopg://evidence_user:s3cr3t@db.internal:5432/evidencedesk"
    )

    assert url.get_backend_name() == "postgresql"
    assert url.password == "s3cr3t"
    label = describe_database_url(url)
    assert "s3cr3t" not in label
    assert "evidence_user" not in label
    assert "evidencedesk" in label


@pytest.mark.parametrize("value", [None, "", "   "])
def test_alembic_rejects_missing_or_blank_url(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
) -> None:
    if value is None:
        monkeypatch.delenv(DATABASE_URL_ENV, raising=False)
    else:
        monkeypatch.setenv(DATABASE_URL_ENV, value)

    with pytest.raises(DatabaseUrlError, match=DATABASE_URL_ENV):
        require_explicit_database_url()
    with pytest.raises(RuntimeError, match=DATABASE_URL_ENV):
        command.upgrade(_alembic_config(), "head")


def test_alembic_and_runtime_resolve_the_same_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "shared target" / "evidence desk.db"
    database_path.parent.mkdir()
    monkeypatch.setenv(DATABASE_URL_ENV, f"sqlite:///{database_path}")

    runtime_url = get_database_url(_settings())
    assert require_explicit_database_url() == runtime_url

    command.upgrade(_alembic_config(), "head")

    engine = create_database_engine(runtime_url)
    try:
        verify_database_schema(engine)
        with engine.connect() as connection:
            version = connection.execute(
                text("SELECT version_num FROM alembic_version")
            ).scalar()
        assert version == "0006_finding_classification"
    finally:
        engine.dispose()


def test_runtime_engine_is_isolated_from_live_database(
    runtime_guard_database_path: Path,
) -> None:
    runtime_path = Path(db_session.engine.url.database)
    read_bind = db_session.ReadSessionLocal.kw["bind"]

    assert runtime_path == runtime_guard_database_path
    assert Path(read_bind.url.database) == runtime_guard_database_path
    assert runtime_path.resolve() != LIVE_DATABASE_PATH.resolve()


# --------------------------------------------------------------------------
# Deterministic .env location
# --------------------------------------------------------------------------

_PROBE_SCRIPT = """
import json
from app.core.config import DOTENV_PATH, settings
from app.db.url import DatabaseUrlError, get_database_url, require_explicit_database_url

try:
    require_explicit_database_url()
    alembic = "resolved"
except DatabaseUrlError:
    alembic = "refused"

print(json.dumps({
    "dotenv_path": str(DOTENV_PATH),
    "lease_seconds": settings.processing_lease_seconds,
    "chunk_max_tokens": settings.chunk_max_tokens,
    "busy_timeout": settings.sqlite_busy_timeout_seconds,
    "database_path": get_database_url(settings).database,
    "alembic": alembic,
}))
"""


def test_dotenv_location_is_project_root_and_absolute() -> None:
    assert DOTENV_PATH.is_absolute()
    assert DOTENV_PATH == PROJECT_ROOT / ".env"
    assert resolve_env_file({}) == DOTENV_PATH
    assert resolve_env_file({"EVIDENCEDESK_ENV_FILE": "  "}) == DOTENV_PATH
    assert resolve_env_file({"EVIDENCEDESK_ENV_FILE": "None"}) is None
    assert resolve_env_file({"EVIDENCEDESK_ENV_FILE": "config/test.env"}) == PROJECT_ROOT / "config" / "test.env"
    # The test suite exports EVIDENCEDESK_ENV_FILE=none (conftest.py).
    assert Settings.model_config["env_file"] is None


@pytest.fixture
def project_copy(tmp_path: Path) -> Path:
    """A throwaway project tree: copied app package plus its own root .env.

    ``DOTENV_PATH`` derives from the location of ``config.py``, so the copy
    reads ``<copy>/.env`` and never the developer's real project file.
    """
    project = tmp_path / "project with space"
    shutil.copytree(
        BACKEND_ROOT / "app",
        project / "backend" / "app",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (tmp_path / "probe.py").write_text(_PROBE_SCRIPT, encoding="utf-8")
    database = (project / "data" / "from dotenv.db").as_posix()
    (project / ".env").write_text(
        f'EVIDENCEDESK_DATABASE_URL="sqlite:///{database}"\n'
        "PROCESSING_LEASE_SECONDS=17\n"
        "CHUNK_MAX_TOKENS=321\n"
        "SQLITE_BUSY_TIMEOUT_SECONDS=4.5\n",
        encoding="utf-8",
    )
    return project


def _run_probe(
    project: Path,
    working_directory: Path,
    application_environment_names: tuple[str, ...],
    extra_environment: dict[str, str] | None = None,
) -> dict[str, object]:
    blocked = {name.upper() for name in application_environment_names}
    environment = {
        key: value
        for key, value in os.environ.items()
        if key.upper() not in blocked and not key.upper().startswith("EVIDENCEDESK_")
    }
    environment["EVIDENCEDESK_BLOCK_PAID_REQUESTS"] = "1"
    environment["PYTHONPATH"] = str(project / "backend")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment.update(extra_environment or {})
    completed = subprocess.run(
        [sys.executable, str(project.parent / "probe.py")],
        cwd=working_directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_dotenv_resolves_identically_from_different_working_directories(
    project_copy: Path,
    tmp_path: Path,
    application_environment_names: tuple[str, ...],
) -> None:
    unrelated = tmp_path / "elsewhere"
    unrelated.mkdir()
    # A decoy .env in the launch directory must never be picked up.
    (unrelated / ".env").write_text(
        "PROCESSING_LEASE_SECONDS=99\nCHUNK_MAX_TOKENS=1\n", encoding="utf-8"
    )
    launch_directories = [
        project_copy,
        project_copy / "backend",
        project_copy / "backend" / "app",
        unrelated,
    ]

    results = [
        _run_probe(project_copy, directory, application_environment_names)
        for directory in launch_directories
    ]

    assert all(result == results[0] for result in results)
    first = results[0]
    assert Path(first["dotenv_path"]).resolve() == (project_copy / ".env").resolve()
    assert first["lease_seconds"] == 17
    assert first["chunk_max_tokens"] == 321
    assert first["busy_timeout"] == 4.5
    assert (
        Path(first["database_path"]).resolve()
        == (project_copy / "data" / "from dotenv.db").resolve()
    )


def test_process_environment_takes_precedence_over_dotenv_from_any_directory(
    project_copy: Path,
    tmp_path: Path,
    application_environment_names: tuple[str, ...],
) -> None:
    override_database = tmp_path / "override dir" / "override.db"
    override = {
        "EVIDENCEDESK_DATABASE_URL": f"sqlite:///{override_database}",
        "PROCESSING_LEASE_SECONDS": "33",
    }

    results = [
        _run_probe(project_copy, directory, application_environment_names, override)
        for directory in (project_copy, tmp_path)
    ]

    assert results[0] == results[1]
    first = results[0]
    assert first["lease_seconds"] == 33  # process environment beats .env
    assert first["chunk_max_tokens"] == 321  # untouched settings still come from .env
    assert Path(first["database_path"]) == override_database
    assert first["alembic"] == "resolved"


def test_alembic_never_loads_the_database_url_from_dotenv(
    project_copy: Path,
    application_environment_names: tuple[str, ...],
) -> None:
    result = _run_probe(project_copy, project_copy, application_environment_names)

    # The runtime saw the .env URL, but Alembic's resolver refuses to use it.
    assert Path(result["database_path"]).name == "from dotenv.db"
    assert result["alembic"] == "refused"
