"""Application settings loaded from environment variables and one project .env file.

Configuration sources, highest precedence first:

1. Process environment variables.
2. The dotenv file at ``ENV_FILE_PATH``: ``DOTENV_PATH`` (``<project root>/.env``) unless
   ``EVIDENCEDESK_ENV_FILE`` selects another file, or ``none`` to read no dotenv file.
3. Defaults declared on ``Settings``.

``DOTENV_PATH`` is derived from this file's location, never from the current
working directory, so Python, Uvicorn and scripts all read the same file no
matter where they are launched. No other directory is searched, and a missing
file is simply skipped. Alembic does not use this module's dotenv support: it
requires ``EVIDENCEDESK_DATABASE_URL`` in the process environment (see
``app.db.url.require_explicit_database_url``).
"""

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DOTENV_PATH = PROJECT_ROOT / ".env"
ENV_FILE_VARIABLE = "EVIDENCEDESK_ENV_FILE"


def resolve_env_file(environ: Mapping[str, str] | None = None) -> Path | None:
    """The dotenv file to read: ``DOTENV_PATH`` unless ``EVIDENCEDESK_ENV_FILE`` is set.

    ``none`` disables dotenv loading; a relative path resolves against the project root.
    """
    raw = (os.environ if environ is None else environ).get(ENV_FILE_VARIABLE)
    if raw is None or not raw.strip():
        return DOTENV_PATH
    if raw.strip().lower() == "none":
        return None
    path = Path(raw.strip()).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


ENV_FILE_PATH = resolve_env_file()


class Settings(BaseSettings):
    """Runtime configuration for the EvidenceDesk API."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        # utf-8-sig: a BOM written by Windows editors would otherwise be glued to the first name.
        env_file_encoding="utf-8-sig",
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
    sqlite_busy_timeout_seconds: float = Field(default=30.0, gt=0)

    # Retrieval defaults
    retrieval_default_top_k: int = Field(default=8, ge=1, le=50)
    retrieval_lexical_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_semantic_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=200)
    retrieval_max_chunks_per_document: int = Field(default=4, ge=1, le=20)

    # Embedding provider configuration ("none", "openai_compatible", "onnx_local")
    embedding_provider: str = "none"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="EVIDENCEDESK_EMBEDDING_API_KEY",
    )
    embedding_model: str | None = None
    embedding_model_version: str = "1"
    embedding_dimensions: int | None = Field(default=None, ge=1)
    embedding_timeout_seconds: float = Field(default=30.0, gt=0)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    onnx_embedding_model_dir: str | None = None
    # Unset means the model's own sentence_bert_config.json limit (else 512).
    onnx_embedding_max_length: int | None = Field(default=None, ge=8, le=8192)

    # Grounded LLM provider configuration ("none", "openai_compatible", "anthropic").
    # EVIDENCEDESK_LLM_API_KEY and LLM_MODEL are shared by every provider.
    llm_provider: str = "none"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="EVIDENCEDESK_LLM_API_KEY",
    )
    llm_model: str | None = None
    llm_timeout_seconds: float = Field(default=60.0, gt=0)
    # Ignored by the anthropic provider: API version 2026-10-21 rejects temperature.
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Response budget per question; anthropic adds ANTHROPIC_THINKING_HEADROOM_TOKENS on top.
    llm_max_output_tokens: int = Field(default=1000, ge=128, le=8192)
    llm_max_context_chunks: int = Field(default=8, ge=1, le=20)
    # Of the top LLM_MAX_CONTEXT_CHUNKS candidates, "adaptive" always sends the strongest
    # QA_CONTEXT_MIN_PASSAGES and adds others only while they are strong relative matches that fit
    # QA_CONTEXT_TOKEN_BUDGET; "fixed" sends all of them (the behaviour before adaptive selection).
    qa_context_strategy: str = Field(default="adaptive", pattern="^(adaptive|fixed)$")
    qa_context_min_passages: int = Field(default=3, ge=1, le=20)
    qa_context_token_budget: int = Field(default=3000, ge=200, le=20000)
    qa_context_relative_floor: float = Field(default=0.30, gt=0, le=1)
    qa_context_semantic_margin: float = Field(default=0.06, ge=0, le=1)
    # Bounded retries for transient upstream failures (connection errors, 429 with
    # retry-after, 500/503/529). Read timeouts are never retried: the request may
    # already have been processed and billed.
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_max_wait_seconds: float = Field(default=20.0, ge=0, le=120)

    # Anthropic Messages API ("anthropic" provider).
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_api_version: str = "2026-10-21"
    # Only needed for API keys that are not scoped to a single workspace.
    anthropic_workspace_id: str | None = None
    # "low" | "medium" | "high" | "xhigh" | "max"; unset uses the model default.
    anthropic_effort: str | None = None
    # "adaptive" | "between_tools" | "disabled"; unset uses the model default.
    anthropic_thinking: str | None = None
    # Extra max_tokens allowed for model thinking, which counts toward max_tokens.
    anthropic_thinking_headroom_tokens: int = Field(default=8000, ge=0, le=64000)
    anthropic_structured_outputs: bool = True

    # Directory for stored uploads. Unset means <project root>/data/uploads; a relative
    # value resolves against the project root, never the current working directory.
    upload_dir: str | None = Field(default=None, validation_alias="EVIDENCEDESK_UPLOAD_DIR")

    # Authentication: bearer session lifetime and failed-login throttling.
    auth_session_hours: int = Field(default=12, ge=1, le=168)
    auth_max_failed_logins: int = Field(default=5, ge=1, le=100)
    auth_lockout_seconds: int = Field(default=300, ge=1, le=86_400)

    # Bounded proactive investigation analysis ("Analyze Documents").
    # Probes are local retrieval only; the passage budget below bounds what the model receives.
    investigation_max_queries: int = Field(default=10, ge=1, le=20)
    investigation_max_evidence_chunks: int = Field(default=14, ge=2, le=40)
    investigation_max_findings: int = Field(default=12, ge=1, le=50)
    investigation_llm_max_output_tokens: int = Field(default=2500, ge=256, le=8192)

    # Local Next.js dev frontend CORS origins
    cors_allow_origins: tuple[str, ...] = (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    )


settings = Settings()
