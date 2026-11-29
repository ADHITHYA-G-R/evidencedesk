"""The test run must not inherit application settings from the developer.

``conftest.py`` clears application-specific environment variables and ignores
the project ``.env`` before ``app`` modules build their global settings.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pydantic_settings import SettingsConfigDict

from app.core.config import Settings, settings

BACKEND_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = Path(__file__).resolve().parent


def _environment_name(field_name: str) -> str:
    field = Settings.model_fields[field_name]
    alias = field.validation_alias
    return (alias if isinstance(alias, str) else field_name).upper()


def test_every_settings_field_is_covered_by_the_environment_clearing_list(
    application_environment_names: tuple[str, ...],
) -> None:
    covered = {name.upper() for name in application_environment_names}
    missing = {
        _environment_name(field_name)
        for field_name in Settings.model_fields
        if _environment_name(field_name) not in covered
    }
    assert not missing, f"add to APPLICATION_ENVIRONMENT_NAMES in conftest.py: {missing}"


def test_only_the_test_guards_remain_in_the_application_environment(
    application_environment_names: tuple[str, ...],
    runtime_guard_database_path: Path,
) -> None:
    names = {name.upper() for name in application_environment_names}
    present = {key.upper(): value for key, value in os.environ.items() if key.upper() in names}
    present.update(
        {key.upper(): value for key, value in os.environ.items() if key.upper().startswith("EVIDENCEDESK_")}
    )

    assert present == {
        "EVIDENCEDESK_DATABASE_URL": f"sqlite:///{runtime_guard_database_path}",
        "EVIDENCEDESK_ENV_FILE": "none",
        "EVIDENCEDESK_BLOCK_PAID_REQUESTS": "1",
    }


@pytest.mark.parametrize(
    "field_name",
    [
        "processing_lease_seconds",
        "processing_lease_renewal_interval_seconds",
        "chunk_max_tokens",
        "chunk_overlap_tokens",
        "tokenizer_encoding",
        "max_upload_bytes",
        "debug",
        "sqlite_busy_timeout_seconds",
    ],
)
def test_global_settings_use_declared_defaults(field_name: str) -> None:
    assert getattr(settings, field_name) == Settings.model_fields[field_name].default


def test_project_dotenv_is_not_read_by_default_but_can_be_passed_explicitly(
    tmp_path: Path,
) -> None:
    dotenv = tmp_path / "leaky.env"
    dotenv.write_text(
        "PROCESSING_LEASE_SECONDS=7\nCHUNK_MAX_TOKENS=3\nSQLITE_BUSY_TIMEOUT_SECONDS=0.5\n",
        encoding="utf-8",
    )

    class LeakyProjectSettings(Settings):
        model_config = SettingsConfigDict(env_file=dotenv, extra="ignore")

    isolated = LeakyProjectSettings()
    explicit = LeakyProjectSettings(_env_file=dotenv)

    assert isolated.processing_lease_seconds == 120
    assert isolated.chunk_max_tokens == 500
    assert isolated.sqlite_busy_timeout_seconds == 30.0
    assert explicit.processing_lease_seconds == 7
    assert explicit.chunk_max_tokens == 3
    assert explicit.sqlite_busy_timeout_seconds == 0.5


def test_individual_tests_can_still_configure_the_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    database = tmp_path / "configured.db"
    monkeypatch.setenv("PROCESSING_LEASE_SECONDS", "7")
    monkeypatch.setenv("SQLITE_BUSY_TIMEOUT_SECONDS", "2.5")
    monkeypatch.setenv("EVIDENCEDESK_DATABASE_URL", f"sqlite:///{database}")

    configured = Settings()

    assert configured.processing_lease_seconds == 7
    assert configured.sqlite_busy_timeout_seconds == 2.5
    assert configured.database_url == f"sqlite:///{database}"


def test_unrelated_environment_variables_are_left_alone() -> None:
    assert "PATH" in {key.upper() for key in os.environ}
    assert "SYSTEMROOT" in {key.upper() for key in os.environ} or os.name != "nt"


def test_conftest_isolates_a_run_whose_environment_leaks_application_settings(
    tmp_path: Path,
) -> None:
    """End to end: a fresh pytest process started with leaking variables."""
    probe = tmp_path / "test_probe_isolation.py"
    probe.write_text(
        textwrap.dedent(
            """
            from pathlib import Path

            from app.core.config import Settings, settings
            from app.db import session


            def test_probe() -> None:
                defaults = Settings.model_fields
                assert settings.processing_lease_seconds == defaults["processing_lease_seconds"].default
                assert settings.chunk_max_tokens == defaults["chunk_max_tokens"].default
                assert settings.debug is False
                assert settings.sqlite_busy_timeout_seconds == 30.0
                database = Path(session.engine.url.database)
                assert "leaked" not in str(database)
                assert database.name == "runtime-guard.db"
                assert database.parent.name.startswith("evidencedesk-tests-")
            """
        ),
        encoding="utf-8",
    )
    leaked_database = tmp_path / "leaked" / "live.db"
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join([str(TESTS_ROOT)]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PROCESSING_LEASE_SECONDS": "999",
            "CHUNK_MAX_TOKENS": "1",
            "SQLITE_BUSY_TIMEOUT_SECONDS": "0.001",
            "DEBUG": "release",  # not a valid bool: would crash settings if it leaked
            "EVIDENCEDESK_DATABASE_URL": f"sqlite:///{leaked_database}",
            "EVIDENCEDESK_ANYTHING_ELSE": "x",
        }
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(BACKEND_ROOT / "pytest.ini"),
            "--rootdir",
            str(BACKEND_ROOT),
            "-p",
            "conftest",
            "-p",
            "no:cacheprovider",
            "-q",
            str(probe),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "1 passed" in completed.stdout
    assert not leaked_database.parent.exists()
