"""Sanitized configuration diagnostics.

Reports where each effective setting came from (process environment, the project ``.env`` or the
built-in default) and detects the configuration mistakes that silently produce the wrong runtime
behaviour: a shell variable overriding ``.env``, an assignment left commented out, a misspelled
variable name, or a provider selected without the files or credentials it needs.

Nothing here ever returns a secret value. Secret settings are reported only as "set" or "not set".
"""

from __future__ import annotations

import difflib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

from app.core.config import DOTENV_PATH, ENV_FILE_PATH, ENV_FILE_VARIABLE, PROJECT_ROOT, Settings

SECRET_FIELDS = frozenset({"llm_api_key", "embedding_api_key"})
KNOWN_LLM_PROVIDERS = frozenset({"none", "disabled", "anthropic", "openai_compatible"})
KNOWN_EMBEDDING_PROVIDERS = frozenset({"none", "disabled", "onnx_local", "openai_compatible"})

# Settings shown by ``config-check``; everything else keeps its default silently.
REPORTED_FIELDS = (
    "database_url",
    "upload_dir",
    "llm_provider",
    "llm_model",
    "llm_api_key",
    "llm_base_url",
    "anthropic_base_url",
    "anthropic_api_version",
    "anthropic_effort",
    "llm_timeout_seconds",
    "llm_max_output_tokens",
    "investigation_llm_max_output_tokens",
    "embedding_provider",
    "embedding_model",
    "onnx_embedding_model_dir",
    "embedding_api_key",
)

# Settings whose silent fallback to the default changes what the application does.
_COMMENT_SENSITIVE = frozenset(
    {
        "LLM_PROVIDER",
        "LLM_MODEL",
        "EVIDENCEDESK_LLM_API_KEY",
        "EMBEDDING_PROVIDER",
        "EMBEDDING_MODEL",
        "ONNX_EMBEDDING_MODEL_DIR",
    }
)
_COMMENTED_ASSIGNMENT = re.compile(r"^\s*#\s*([A-Za-z_][A-Za-z0-9_]*)\s*=")


@dataclass(frozen=True, slots=True)
class SettingReport:
    env_name: str
    display_value: str
    source: str  # "process environment" | ".env" | "default"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    level: str  # "error" | "warning" | "info"
    message: str


def env_name_for(field_name: str) -> str:
    field = Settings.model_fields[field_name]
    alias = field.validation_alias
    return alias if isinstance(alias, str) else field_name.upper()


def resolve_project_path(value: str | os.PathLike[str]) -> Path:
    """Resolve a configured path; relative paths are anchored at the project root, not the cwd."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def _read_dotenv(path: Path | None) -> tuple[dict[str, str | None], list[str], set[str]]:
    """Return (values, duplicate names, names that appear only as commented-out assignments)."""
    if path is None or not path.is_file():
        return {}, [], set()
    values = {key.upper(): value for key, value in dotenv_values(path, encoding="utf-8-sig").items()}
    seen: set[str] = set()
    duplicates: list[str] = []
    commented: set[str] = set()
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        match = _COMMENTED_ASSIGNMENT.match(line)
        if match:
            commented.add(match.group(1).upper())
            continue
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name = stripped.split("=", 1)[0].strip().removeprefix("export ").strip().upper()
            if name in seen and name not in duplicates:
                duplicates.append(name)
            seen.add(name)
    return values, duplicates, commented - set(values)


def _display(field_name: str, value: object) -> str:
    if field_name in SECRET_FIELDS:
        if isinstance(value, SecretStr) and value.get_secret_value().strip():
            return "set (hidden)"
        return "not set"
    if value is None or value == "":
        return "(unset)"
    if field_name == "database_url":
        from app.db.url import DatabaseUrlError, describe_database_url, normalize_database_url

        try:
            return describe_database_url(normalize_database_url(str(value)))
        except DatabaseUrlError:
            return "(invalid; see diagnostics)"
    return str(value)


def describe_settings(
    app_settings: Settings,
    *,
    environ: Mapping[str, str] | None = None,
    dotenv_path: Path | None = ENV_FILE_PATH,
) -> list[SettingReport]:
    env = {key.upper(): value for key, value in (os.environ if environ is None else environ).items()}
    dotenv, _, _ = _read_dotenv(dotenv_path)
    reports: list[SettingReport] = []
    for field_name in REPORTED_FIELDS:
        name = env_name_for(field_name)
        if name in env:
            source = "process environment"
        elif name in dotenv:
            source = ".env"
        else:
            source = "default"
        reports.append(SettingReport(name, _display(field_name, getattr(app_settings, field_name)), source))
    return reports


def _is_blank_secret(value: SecretStr | None) -> bool:
    return value is None or not value.get_secret_value().strip()


def diagnose(
    app_settings: Settings,
    *,
    environ: Mapping[str, str] | None = None,
    dotenv_path: Path | None = ENV_FILE_PATH,
) -> list[Diagnostic]:
    """Sanitized findings about the effective configuration. Never includes secret values."""
    env = {key.upper(): value for key, value in (os.environ if environ is None else environ).items()}
    dotenv, duplicates, commented_only = _read_dotenv(dotenv_path)
    known = {env_name_for(name) for name in Settings.model_fields}
    out: list[Diagnostic] = []

    if dotenv_path is None:
        out.append(
            Diagnostic("info", f"{ENV_FILE_VARIABLE}=none: no .env file is read; using process environment and defaults.")
        )
    elif not dotenv_path.is_file():
        out.append(Diagnostic("info", f"No .env file at {dotenv_path}; using process environment and defaults."))
    elif dotenv_path != DOTENV_PATH:
        out.append(Diagnostic("info", f"{ENV_FILE_VARIABLE} selects {dotenv_path} instead of {DOTENV_PATH}."))

    for name in sorted(known):
        if name in env and name in dotenv and (env[name] or "") != (dotenv[name] or ""):
            hidden = "KEY" in name or name == "EVIDENCEDESK_DATABASE_URL"
            shown = "(hidden)" if hidden else f"'{env[name]}' instead of '{dotenv[name]}'"
            out.append(
                Diagnostic(
                    "warning",
                    f"{name} is set in the process environment, which overrides .env: using {shown}. "
                    f"Remove it from the shell (PowerShell: Remove-Item Env:{name}) to use the .env value.",
                )
            )
    for name in sorted(commented_only & _COMMENT_SENSITIVE):
        if name not in env:
            out.append(
                Diagnostic(
                    "info",
                    f"{name} appears in .env only as a commented-out line, so its default is used. "
                    "Remove the leading '#' to apply it.",
                )
            )
    for name in duplicates:
        out.append(Diagnostic("warning", f"{name} is assigned more than once in .env; the last assignment wins."))
    for name in sorted(set(dotenv) - known):
        suggestion = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.8)
        if suggestion:
            out.append(
                Diagnostic("warning", f".env sets {name}, which EvidenceDesk does not read. Did you mean {suggestion[0]}?")
            )

    llm = (app_settings.llm_provider or "none").strip().lower()
    if llm not in KNOWN_LLM_PROVIDERS:
        out.append(Diagnostic("error", f"LLM_PROVIDER '{app_settings.llm_provider}' is not supported."))
    if llm in ("anthropic", "openai_compatible"):
        if not (app_settings.llm_model or "").strip():
            out.append(Diagnostic("error", f"LLM_PROVIDER is '{llm}' but LLM_MODEL is not set."))
        if llm == "anthropic" and _is_blank_secret(app_settings.llm_api_key):
            out.append(Diagnostic("error", "LLM_PROVIDER is 'anthropic' but EVIDENCEDESK_LLM_API_KEY is not set."))
    elif not _is_blank_secret(app_settings.llm_api_key):
        out.append(Diagnostic("info", "EVIDENCEDESK_LLM_API_KEY is set but LLM_PROVIDER is 'none'; the key is unused."))

    embedding = (app_settings.embedding_provider or "none").strip().lower()
    if embedding not in KNOWN_EMBEDDING_PROVIDERS:
        out.append(Diagnostic("error", f"EMBEDDING_PROVIDER '{app_settings.embedding_provider}' is not supported."))
    if embedding == "onnx_local":
        if not app_settings.onnx_embedding_model_dir:
            out.append(Diagnostic("error", "EMBEDDING_PROVIDER is 'onnx_local' but ONNX_EMBEDDING_MODEL_DIR is not set."))
        else:
            model_dir = resolve_project_path(app_settings.onnx_embedding_model_dir)
            missing = [name for name in ("model.onnx", "vocab.txt") if not (model_dir / name).is_file()]
            if not model_dir.is_dir():
                out.append(Diagnostic("error", f"ONNX_EMBEDDING_MODEL_DIR does not exist: {model_dir}"))
            elif missing:
                out.append(Diagnostic("error", f"ONNX_EMBEDDING_MODEL_DIR is missing {', '.join(missing)}: {model_dir}"))
    elif embedding in ("none", "disabled") and (app_settings.onnx_embedding_model_dir or app_settings.embedding_model):
        out.append(
            Diagnostic(
                "warning",
                "Embedding model settings are present but EMBEDDING_PROVIDER is 'none', so retrieval is lexical only.",
            )
        )

    if app_settings.database_url and app_settings.database_url.strip():
        from app.db.url import DatabaseUrlError, normalize_database_url

        try:
            normalize_database_url(app_settings.database_url)
        except DatabaseUrlError as exc:
            out.append(Diagnostic("error", str(exc)))
    if app_settings.upload_dir and not Path(app_settings.upload_dir).expanduser().is_absolute():
        out.append(
            Diagnostic(
                "info",
                f"EVIDENCEDESK_UPLOAD_DIR is relative; it resolves against the project root: "
                f"{resolve_project_path(app_settings.upload_dir)}",
            )
        )
    return out


__all__ = [
    "Diagnostic",
    "SettingReport",
    "describe_settings",
    "diagnose",
    "env_name_for",
    "resolve_project_path",
]
