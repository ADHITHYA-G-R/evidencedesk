"""Application settings loaded from environment variables and one project .env file.

Configuration sources, highest precedence first:

1. Process environment variables.
2. The dotenv file at ``DOTENV_PATH`` (``<project root>/.env``).
3. Defaults declared on ``Settings``.

``DOTENV_PATH`` is derived from this file's location, never from the current
working directory, so Python, Uvicorn and scripts all read the same file no
matter where they are launched. No other directory is searched, and a missing
file is simply skipped. Alembic does not use this module's dotenv support: it
requires ``EVIDENCEDESK_DATABASE_URL`` in the process environment (see
``app.db.url.require_explicit_database_url``).
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOTENV_PATH = PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Basic runtime configuration for the EvidenceDesk API."""

    model_config = SettingsConfigDict(
        env_file=DOTENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "EvidenceDesk"
    app_version: str = "0.1.0"
    debug: bool = False
    max_upload_bytes: int = 10 * 1024 * 1024
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 75
    tokenizer_encoding: str = "cl100k_base"
    # Processing lease: how long a PROCESSING claim remains exclusive, and how
    # often an in-flight attempt renews that lease via a side-session heartbeat.
    processing_lease_seconds: int = 120
    processing_lease_renewal_interval_seconds: int = 30
    # Raw value is resolved by app.db.url.get_database_url; kept as an
    # unvalidated string so validation errors can never echo credentials.
    # Unset means the project-root development database (data/evidencedesk.db).
    database_url: str | None = Field(
        default=None,
        validation_alias="EVIDENCEDESK_DATABASE_URL",
    )
    # How long a SQLite writer waits for another writer's lock before failing.
    #
    # Known limitation: the lease heartbeat renews through an ordinary write
    # transaction, so it waits for the same lock. If that wait exceeds this
    # timeout, the renewal fails and the attempt is treated as having lost its
    # lease (HTTP 409) even though the lease may still be valid. Keep this value
    # well below processing_lease_seconds - processing_lease_renewal_interval_seconds
    # (the defaults, 30 s against 90 s, satisfy that); very small values make
    # ordinary lock contention look like a lost lease. This is documented, not
    # enforced.
    sqlite_busy_timeout_seconds: float = Field(default=30.0, gt=0)


settings = Settings()
