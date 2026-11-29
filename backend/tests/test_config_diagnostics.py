"""Configuration sources, cwd independence and sanitized diagnostics.

Every test uses its own temporary .env; the developer's project .env is never read.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, Settings
from app.core.config_diagnostics import describe_settings, diagnose, resolve_project_path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-ant-test-secret-value-0123456789abcdef"


def _settings(dotenv: Path, **overrides: object) -> Settings:
    return Settings(_env_file=dotenv, **overrides)


def _messages(findings) -> str:  # noqa: ANN001
    return "\n".join(f"{f.level}: {f.message}" for f in findings)


def test_process_environment_override_of_dotenv_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("EMBEDDING_PROVIDER=onnx_local\nONNX_EMBEDDING_MODEL_DIR=models/x\n", encoding="utf-8")
    environ = {"EMBEDDING_PROVIDER": "none"}
    monkeypatch.setenv("EMBEDDING_PROVIDER", "none")
    settings = _settings(dotenv)
    assert settings.embedding_provider == "none"  # documented precedence: process env wins

    text = _messages(diagnose(settings, environ=environ, dotenv_path=dotenv))
    assert "EMBEDDING_PROVIDER is set in the process environment, which overrides .env" in text
    assert "'none' instead of 'onnx_local'" in text
    assert "Remove-Item Env:EMBEDDING_PROVIDER" in text
    sources = {r.env_name: r.source for r in describe_settings(settings, environ=environ, dotenv_path=dotenv)}
    assert sources["EMBEDDING_PROVIDER"] == "process environment"
    assert sources["ONNX_EMBEDDING_MODEL_DIR"] == ".env"


def test_commented_out_provider_and_misspelled_names_are_explained(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# EMBEDDING_PROVIDER=onnx_local\n# ANTHROPIC_EFFORT=medium\nEMBEDING_MODEL=bge-small-en-v1.5\n",
        encoding="utf-8",
    )
    settings = _settings(dotenv)
    assert settings.embedding_provider == "none"
    text = _messages(diagnose(settings, environ={}, dotenv_path=dotenv))
    assert "EMBEDDING_PROVIDER appears in .env only as a commented-out line" in text
    assert "ANTHROPIC_EFFORT" not in text  # optional settings stay quiet
    assert "EMBEDING_MODEL, which EvidenceDesk does not read. Did you mean EMBEDDING_MODEL?" in text


def test_dotenv_written_with_a_bom_still_applies_its_first_variable(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_bytes("EMBEDDING_PROVIDER=onnx_local\nLLM_PROVIDER=none\n".encode("utf-8-sig"))
    assert _settings(dotenv).embedding_provider == "onnx_local"


def test_provider_conflicts_are_errors_and_secrets_are_never_shown(tmp_path: Path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("", encoding="utf-8")
    missing_dir = _settings(dotenv, embedding_provider="onnx_local", onnx_embedding_model_dir="no/such/model")
    text = _messages(diagnose(missing_dir, environ={}, dotenv_path=dotenv))
    assert "error: ONNX_EMBEDDING_MODEL_DIR does not exist" in text
    assert str(PROJECT_ROOT / "no" / "such" / "model") in text  # resolved against the project root

    no_key = _settings(dotenv, llm_provider="anthropic", llm_model="claude-x")
    assert "EVIDENCEDESK_LLM_API_KEY is not set" in _messages(diagnose(no_key, environ={}, dotenv_path=dotenv))

    with_key = _settings(dotenv, llm_provider="anthropic", EVIDENCEDESK_LLM_API_KEY=SECRET)
    shown = describe_settings(with_key, environ={"EVIDENCEDESK_LLM_API_KEY": SECRET}, dotenv_path=dotenv)
    assert {r.env_name: r.display_value for r in shown}["EVIDENCEDESK_LLM_API_KEY"] == "set (hidden)"
    override_dotenv = tmp_path / "override.env"
    override_dotenv.write_text("EVIDENCEDESK_LLM_API_KEY=other-value\n", encoding="utf-8")
    findings = diagnose(with_key, environ={"EVIDENCEDESK_LLM_API_KEY": SECRET}, dotenv_path=override_dotenv)
    rendered = _messages(findings) + repr(shown)
    assert SECRET not in rendered and "other-value" not in rendered
    assert "LLM_MODEL is not set" in rendered

    stray = _settings(dotenv, embedding_provider="none", onnx_embedding_model_dir="models/bge")
    assert "retrieval is lexical only" in _messages(diagnose(stray, environ={}, dotenv_path=dotenv))
    relative_db = _settings(dotenv, EVIDENCEDESK_DATABASE_URL="sqlite:///../data/evidencedesk.db")
    assert "must use an absolute SQLite file path" in _messages(diagnose(relative_db, environ={}, dotenv_path=dotenv))


def test_relative_paths_resolve_against_the_project_root_from_any_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = (PROJECT_ROOT / "data" / "uploads-x").resolve()
    for cwd in (tmp_path, BACKEND_ROOT, PROJECT_ROOT):
        monkeypatch.chdir(cwd)
        assert resolve_project_path("data/uploads-x") == expected
    absolute = tmp_path / "abs"
    assert resolve_project_path(str(absolute)) == absolute.resolve()


# ----------------------------------------------------------------------------- subprocess, real CLI

_PROBE = """
import json
from app.core.config import settings
from app.services import storage
from app.services.embeddings import build_embedding_provider
from app.core.config_diagnostics import resolve_project_path
print(json.dumps({
    "embedding_provider": settings.embedding_provider,
    "onnx_dir": str(resolve_project_path(settings.onnx_embedding_model_dir)),
    "upload_dir": str(storage.UPLOAD_DIRECTORY),
    "llm_provider": settings.llm_provider,
}))
"""


@pytest.fixture
def project_copy(tmp_path: Path) -> Path:
    project = tmp_path / "copy with space"
    shutil.copytree(BACKEND_ROOT / "app", project / "backend" / "app", ignore=shutil.ignore_patterns("__pycache__"))
    (project / "models" / "bge").mkdir(parents=True)
    (project / ".env").write_text(
        "EMBEDDING_PROVIDER=onnx_local\n"
        "ONNX_EMBEDDING_MODEL_DIR=models/bge\n"
        "EMBEDDING_MODEL=bge\n"
        "EVIDENCEDESK_UPLOAD_DIR=data/uploads-from-dotenv\n"
        "LLM_PROVIDER=none\n",
        encoding="utf-8",
    )
    (tmp_path / "probe.py").write_text(_PROBE, encoding="utf-8")
    return project


def _clean_env(project: Path, application_environment_names: tuple[str, ...]) -> dict[str, str]:
    blocked = {name.upper() for name in application_environment_names}
    env = {k: v for k, v in os.environ.items() if k.upper() not in blocked and not k.upper().startswith("EVIDENCEDESK_")}
    env["EVIDENCEDESK_BLOCK_PAID_REQUESTS"] = "1"
    env["PYTHONPATH"] = str(project / "backend")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_cli_and_runtime_read_the_root_dotenv_identically_from_root_backend_and_elsewhere(
    project_copy: Path, tmp_path: Path, application_environment_names: tuple[str, ...]
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / ".env").write_text("EMBEDDING_PROVIDER=none\n", encoding="utf-8")  # decoy, never read
    env = _clean_env(project_copy, application_environment_names)
    probes, checks = [], []
    for cwd in (project_copy, project_copy / "backend", elsewhere):
        probe = subprocess.run(
            [sys.executable, "-W", "ignore", str(tmp_path / "probe.py")],
            cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        assert probe.returncode == 0, probe.stderr
        probes.append(json.loads(probe.stdout.strip().splitlines()[-1]))
        check = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "app.cli", "config-check"],
            cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        checks.append(check)

    assert all(p == probes[0] for p in probes)
    assert probes[0]["embedding_provider"] == "onnx_local"
    assert Path(probes[0]["onnx_dir"]) == (project_copy / "models" / "bge").resolve()
    assert Path(probes[0]["upload_dir"]) == (project_copy / "data" / "uploads-from-dotenv").resolve()
    outputs = [c.stdout for c in checks]
    assert all(o == outputs[0] for o in outputs)
    assert "onnx_local" in outputs[0] and "[.env]" in outputs[0]
    # model.onnx/vocab.txt are absent in the copy, so the check must fail loudly rather than silently.
    assert all(c.returncode == 1 for c in checks)
    assert "ONNX_EMBEDDING_MODEL_DIR is missing model.onnx, vocab.txt" in outputs[0]


def test_a_shell_override_of_the_dotenv_provider_is_reported_from_root_and_backend(
    project_copy: Path, tmp_path: Path, application_environment_names: tuple[str, ...]
) -> None:
    env = _clean_env(project_copy, application_environment_names)
    env["EMBEDDING_PROVIDER"] = "none"
    for cwd in (project_copy, project_copy / "backend"):
        probe = subprocess.run(
            [sys.executable, "-W", "ignore", str(tmp_path / "probe.py")],
            cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        assert probe.returncode == 0, probe.stderr
        assert json.loads(probe.stdout.strip().splitlines()[-1])["embedding_provider"] == "none"
        check = subprocess.run(
            [sys.executable, "-W", "ignore", "-m", "app.cli", "config-check"],
            cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False,
        )
        assert "[process environment]" in check.stdout
        assert (
            "EMBEDDING_PROVIDER is set in the process environment, which overrides .env: "
            "using 'none' instead of 'onnx_local'" in check.stdout
        )
        assert "Remove-Item Env:EMBEDDING_PROVIDER" in check.stdout
