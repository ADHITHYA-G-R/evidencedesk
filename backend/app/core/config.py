"""Application settings loaded from environment variables and optional .env files."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Basic runtime configuration for the EvidenceDesk API."""

    model_config = SettingsConfigDict(
        env_file=".env",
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


settings = Settings()
