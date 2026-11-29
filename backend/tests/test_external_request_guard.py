"""Default-deny external model access during automated tests.

Every provider is configured with a fake key and an unreachable host, and the socket layer is
replaced by a recorder, so these tests can never transmit anything even if the guard regressed.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.core.external_requests import (
    ExternalRequestBlockedError,
    external_requests_blocked,
    guarded_transport,
)
from app.services.embeddings import OpenAICompatibleEmbeddingProvider, build_embedding_provider
from app.services.llm import OpenAICompatibleLLMProvider, build_llm_provider
from app.services.llm_anthropic import AnthropicLLMProvider

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
FAKE_KEY = "sk-test-not-a-real-key-0123456789"
UNREACHABLE = "https://provider.invalid"


@pytest.fixture
def network_attempts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    attempts: list[str] = []

    def record(name: str):  # noqa: ANN202
        def refuse(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            attempts.append(name)
            raise OSError(f"network access attempted via {name}")

        return refuse

    monkeypatch.setattr(socket, "getaddrinfo", record("getaddrinfo"))
    monkeypatch.setattr(socket, "create_connection", record("create_connection"))
    monkeypatch.setattr(socket.socket, "connect", record("socket.connect"))
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record("HTTPTransport.handle_request"))
    return attempts


def _providers() -> list[tuple[str, object]]:
    return [
        (
            "anthropic",
            lambda transport: AnthropicLLMProvider(
                api_key=SecretStr(FAKE_KEY), model_name="claude-test", base_url=UNREACHABLE, transport=transport
            ).complete_json("system", "user"),
        ),
        (
            "openai_compatible_llm",
            lambda transport: OpenAICompatibleLLMProvider(
                base_url=f"{UNREACHABLE}/v1", model_name="test-model", api_key=SecretStr(FAKE_KEY), transport=transport
            ).complete_json("system", "user"),
        ),
        (
            "openai_compatible_embeddings",
            lambda transport: OpenAICompatibleEmbeddingProvider(
                base_url=f"{UNREACHABLE}/v1", model_name="test-embed", api_key=SecretStr(FAKE_KEY), transport=transport
            ).embed_texts(["text"]),
        ),
    ]


def test_the_suite_runs_with_external_requests_blocked_and_no_dotenv() -> None:
    assert external_requests_blocked()
    assert os.environ["EVIDENCEDESK_ENV_FILE"] == "none"
    assert Settings.model_config["env_file"] is None


@pytest.mark.parametrize("name", [name for name, _ in _providers()])
@pytest.mark.parametrize("transport", [None, "real"])
def test_provider_requests_fail_before_any_connection_is_opened(
    name: str, transport: str | None, network_attempts: list[str]
) -> None:
    call = dict(_providers())[name]
    with pytest.raises(ExternalRequestBlockedError, match="nothing was sent") as excinfo:
        call(httpx.HTTPTransport() if transport == "real" else None)
    assert network_attempts == []
    assert FAKE_KEY not in str(excinfo.value)


def test_providers_built_from_settings_are_blocked(network_attempts: list[str]) -> None:
    anthropic = build_llm_provider(
        Settings(
            _env_file=None,
            llm_provider="anthropic",
            llm_model="claude-test",
            EVIDENCEDESK_LLM_API_KEY=FAKE_KEY,
            anthropic_base_url=UNREACHABLE,
            llm_max_retries=3,
        )
    )
    assert anthropic is not None
    with pytest.raises(ExternalRequestBlockedError):
        anthropic.complete_json("system", "user")  # type: ignore[attr-defined]

    embeddings = build_embedding_provider(
        Settings(
            _env_file=None,
            embedding_provider="openai_compatible",
            embedding_base_url=f"{UNREACHABLE}/v1",
            embedding_model="test-embed",
            EVIDENCEDESK_EMBEDDING_API_KEY=FAKE_KEY,
        )
    )
    assert embeddings is not None
    with pytest.raises(ExternalRequestBlockedError):
        embeddings.embed_texts(["text"])
    assert network_attempts == []


def test_in_memory_transports_are_untouched_and_the_switch_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    mock = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    assert guarded_transport(mock) is mock
    monkeypatch.delenv("EVIDENCEDESK_BLOCK_PAID_REQUESTS")
    assert not external_requests_blocked()
    assert guarded_transport(None) is None


_CHILD_PROBE = r"""
import json, socket, sys
attempts = []
def refuse(*args, **kwargs):
    attempts.append("network")
    raise OSError("network access attempted")
socket.getaddrinfo = refuse
socket.create_connection = refuse
socket.socket.connect = refuse

from app.core.config import ENV_FILE_PATH, settings
from app.core.external_requests import ExternalRequestBlockedError
from app.services.llm import build_llm_provider

result = {
    "env_file": None if ENV_FILE_PATH is None else str(ENV_FILE_PATH),
    "llm_provider": settings.llm_provider,
    "llm_key_configured": settings.llm_api_key is not None and bool(settings.llm_api_key.get_secret_value().strip()),
    "embedding_provider": settings.embedding_provider,
}
if len(sys.argv) > 1 and sys.argv[1] == "--attempt":
    provider = build_llm_provider(settings)
    try:
        provider.complete_json("system", "user")
        result["attempt"] = "sent"
    except ExternalRequestBlockedError:
        result["attempt"] = "blocked"
result["network_attempts"] = len(attempts)
print(json.dumps(result))
"""


def _run_child(tmp_path: Path, cwd: Path, extra_env: dict[str, str], *args: str) -> dict[str, object]:
    probe = tmp_path / "child_probe.py"
    probe.write_text(_CHILD_PROBE, encoding="utf-8")
    env = dict(os.environ)  # exactly what a test subprocess inherits
    env.update(extra_env)
    env["PYTHONPATH"] = str(BACKEND_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-W", "ignore", str(probe), *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert FAKE_KEY not in completed.stdout + completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("cwd", [PROJECT_ROOT, BACKEND_ROOT])
def test_test_subprocesses_never_load_the_project_dotenv(tmp_path: Path, cwd: Path) -> None:
    child = _run_child(tmp_path, cwd, {})
    assert child == {
        "env_file": None,
        "llm_provider": "none",
        "llm_key_configured": False,
        "embedding_provider": "none",
        "network_attempts": 0,
    }


def test_a_test_subprocess_that_configures_a_provider_is_blocked_before_sending(tmp_path: Path) -> None:
    configured = {
        "LLM_PROVIDER": "anthropic",
        "LLM_MODEL": "claude-test",
        "EVIDENCEDESK_LLM_API_KEY": FAKE_KEY,
        "ANTHROPIC_BASE_URL": UNREACHABLE,
    }
    child = _run_child(tmp_path, BACKEND_ROOT, configured, "--attempt")
    assert child["llm_key_configured"] is True
    assert child["attempt"] == "blocked"
    assert child["network_attempts"] == 0


@pytest.mark.parametrize("cwd", [PROJECT_ROOT, BACKEND_ROOT])
def test_a_synthetic_env_file_activates_the_local_embedding_provider_from_any_directory(
    tmp_path: Path, cwd: Path
) -> None:
    env_file = tmp_path / "synthetic.env"
    env_file.write_text(
        "EMBEDDING_PROVIDER=onnx_local\nEMBEDDING_MODEL=bge-test\nLLM_PROVIDER=none\n", encoding="utf-8"
    )
    child = _run_child(tmp_path, cwd, {"EVIDENCEDESK_ENV_FILE": str(env_file)})
    assert child["env_file"] == str(env_file)
    assert child["embedding_provider"] == "onnx_local"
    assert child["llm_key_configured"] is False

    overridden = _run_child(
        tmp_path, cwd, {"EVIDENCEDESK_ENV_FILE": str(env_file), "EMBEDDING_PROVIDER": "none"}
    )
    assert overridden["embedding_provider"] == "none"  # process environment beats the file
