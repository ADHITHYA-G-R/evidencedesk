"""Anthropic provider contract tests.

Every response in this module comes from ``httpx.MockTransport``. These tests verify how
EvidenceDesk formats requests, authenticates, parses structured output and maps failures.
They make no network calls and say nothing about the quality or behaviour of any real model.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from app.api.llm_errors import llm_http_exception
from app.core.config import Settings
from app.services.llm import (
    GROUNDED_ANSWER_SCHEMA,
    LLMBillingError,
    LLMCredentialsError,
    LLMGenerationError,
    LLMModelNotFoundError,
    LLMOutputFormatError,
    LLMOverloadedError,
    LLMPermissionError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMTimeoutError,
    LLMTruncatedError,
    LLMUnavailableError,
    PromptEvidenceItem,
    build_llm_provider,
)
from app.services.llm_anthropic import AnthropicLLMProvider, build_anthropic_provider

KEY = "sk-ant-test-0123456789-DO-NOT-LEAK"

GOOD_ANSWER = {
    "answer": "Payment is due within 30 calendar days.",
    "answer_status": "answered",
    "cited_evidence_ids": ["E1"],
    "supporting_quotes": [{"evidence_id": "E1", "quote": "30 calendar days"}],
    "uncertainty_or_gaps": None,
    "warnings": [],
}

EVIDENCE = [
    PromptEvidenceItem(
        evidence_id="E1",
        document_id="d1",
        filename="agreement.pdf",
        location_label="page 2",
        section_label=None,
        text="Invoices are payable within 30 calendar days.",
    )
]


def message_response(
    text: str,
    *,
    stop_reason: str = "end_turn",
    content: list[dict] | None = None,
    usage: dict | None = None,
) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"request-id": "req_mock_123"},
        json={
            "id": "msg_mock",
            "type": "message",
            "role": "assistant",
            "model": "claude-mock-model",
            "content": content if content is not None else [{"type": "text", "text": text}],
            "stop_reason": stop_reason,
            "usage": usage
            or {
                "input_tokens": 321,
                "output_tokens": 45,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens_details": {"thinking_tokens": 12},
            },
        },
    )


def error_response(
    status: int,
    error_type: str,
    message: str = "mock failure",
    *,
    headers: dict[str, str] | None = None,
    error_code: str | None = None,
) -> httpx.Response:
    error: dict = {"type": error_type, "message": message}
    if error_code:
        error["details"] = {"error_code": error_code}
    return httpx.Response(
        status,
        headers={"request-id": "req_mock_err", **(headers or {})},
        json={"type": "error", "error": error, "request_id": "req_mock_err"},
    )


class MockAnthropic:
    """Scripted transport: each call pops the next handler (the last one repeats)."""

    def __init__(self, *handlers: Callable[[httpx.Request], httpx.Response | Exception]) -> None:
        self.handlers = list(handlers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self.handlers.pop(0) if len(self.handlers) > 1 else self.handlers[0]
        result = handler(request)
        if isinstance(result, Exception):
            raise result
        return result

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].content.decode("utf-8"))


def make_provider(mock: MockAnthropic, **overrides) -> tuple[AnthropicLLMProvider, list[float]]:  # noqa: ANN003
    sleeps: list[float] = []
    options = {
        "api_key": SecretStr(KEY),
        "model_name": "claude-mock-model",
        "transport": mock.transport,
        "sleep": sleeps.append,
    }
    options.update(overrides)
    return AnthropicLLMProvider(**options), sleeps


def ok(text: str = json.dumps(GOOD_ANSWER)) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: message_response(text)


# ----------------------------------------------------------------------------- requests


def test_request_uses_messages_endpoint_bearer_auth_and_pinned_version() -> None:
    mock = MockAnthropic(ok())
    provider, _ = make_provider(mock)
    provider.generate_grounded_answer(question="When is payment due?", evidence_items=EVIDENCE)

    request = mock.requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert request.headers["anthropic-version"] == "2026-10-21"
    assert request.headers["content-type"] == "application/json"
    assert "x-api-key" not in request.headers
    assert "anthropic-workspace-id" not in request.headers


def test_workspace_header_is_sent_only_when_configured() -> None:
    mock = MockAnthropic(ok())
    provider, _ = make_provider(mock, workspace_id="wrkspc_mock_1", api_version="2026-10-21")
    provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE)
    assert mock.requests[0].headers["anthropic-workspace-id"] == "wrkspc_mock_1"


def test_body_has_structured_output_schema_and_no_sampling_parameters() -> None:
    mock = MockAnthropic(ok())
    provider, _ = make_provider(
        mock, max_output_tokens=1500, thinking_headroom_tokens=6000, effort="medium", thinking="adaptive"
    )
    provider.generate_grounded_answer(question="When is payment due?", evidence_items=EVIDENCE)
    body = mock.body()

    assert body["model"] == "claude-mock-model"
    assert body["max_tokens"] == 7500
    assert "UNTRUSTED DOCUMENT DATA" in body["system"]
    assert body["messages"] == [{"role": "user", "content": body["messages"][0]["content"]}]
    assert "When is payment due?" in body["messages"][0]["content"]
    assert '<evidence id="E1"' in body["messages"][0]["content"]
    for forbidden in ("temperature", "top_p", "top_k", "output_format", "stream"):
        assert forbidden not in body
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": GROUNDED_ANSWER_SCHEMA}
    assert body["output_config"]["effort"] == "medium"
    assert body["thinking"] == {"type": "adaptive"}


def test_output_schema_follows_structured_output_rules() -> None:
    def walk(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node["properties"]) == set(node["required"])
            for forbidden in ("minLength", "maxLength", "minimum", "maximum", "oneOf"):
                assert forbidden not in node
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(GROUNDED_ANSWER_SCHEMA)
    from app.services.investigation_analysis import ANALYSIS_OUTPUT_SCHEMA

    walk(ANALYSIS_OUTPUT_SCHEMA)


def test_structured_outputs_can_be_disabled_and_schema_omitted() -> None:
    mock = MockAnthropic(ok())
    provider, _ = make_provider(mock, structured_outputs=False)
    provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE)
    assert "output_config" not in mock.body()

    mock2 = MockAnthropic(ok("{}"))
    provider2, _ = make_provider(mock2)
    provider2.complete_json("system", "user")
    assert "output_config" not in mock2.body()


def test_max_tokens_is_capped() -> None:
    mock = MockAnthropic(ok("{}"))
    provider, _ = make_provider(mock, thinking_headroom_tokens=64000)
    provider.complete_json("s", "u", max_output_tokens=8000)
    assert mock.body()["max_tokens"] == 32000


# ----------------------------------------------------------------------------- responses


def test_thinking_blocks_are_ignored_and_usage_is_recorded() -> None:
    mock = MockAnthropic(
        lambda _r: message_response(
            "",
            content=[
                {"type": "thinking", "thinking": "private reasoning", "signature": "sig"},
                {"type": "text", "text": json.dumps(GOOD_ANSWER)},
            ],
        )
    )
    provider, _ = make_provider(mock)
    raw = provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE)

    assert raw.answer_status == "answered"
    assert raw.cited_evidence_ids == ("E1",)
    assert raw.supporting_quotes[0].quote == "30 calendar days"
    usage = provider.last_usage
    assert usage is not None
    assert usage.request_id == "req_mock_123"
    assert (usage.input_tokens, usage.output_tokens, usage.thinking_tokens) == (321, 45, 12)
    assert usage.stop_reason == "end_turn" and usage.attempts == 1
    assert "private reasoning" not in json.dumps(usage.as_dict())
    assert provider.identity.provider == "anthropic"


def test_enum_capitalization_differences_are_tolerated() -> None:
    answer = {**GOOD_ANSWER, "answer_status": "Answered "}
    provider, _ = make_provider(MockAnthropic(ok(json.dumps(answer))))
    assert provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE).answer_status == "answered"


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        json.dumps(["a list"]),
        json.dumps({k: v for k, v in GOOD_ANSWER.items() if k != "answer"}),
        json.dumps({**GOOD_ANSWER, "answer_status": "definitely"}),
        json.dumps({**GOOD_ANSWER, "supporting_quotes": [{"evidence_id": "E1"}]}),
        json.dumps({**GOOD_ANSWER, "cited_evidence_ids": "E1"}),
    ],
)
def test_malformed_or_non_conforming_output_is_rejected(text: str) -> None:
    provider, _ = make_provider(MockAnthropic(ok(text)))
    with pytest.raises(LLMOutputFormatError):
        provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE)


def test_refusal_truncation_and_odd_stop_reasons_have_specific_errors() -> None:
    provider, _ = make_provider(MockAnthropic(lambda _r: message_response("", stop_reason="refusal", content=[])))
    with pytest.raises(LLMRefusalError):
        provider.complete_json("s", "u")
    assert provider.last_usage is not None and provider.last_usage.stop_reason == "refusal"

    truncated = '{"answer": "cut off'
    provider, _ = make_provider(MockAnthropic(lambda _r: message_response(truncated, stop_reason="max_tokens")))
    with pytest.raises(LLMTruncatedError, match="LLM_MAX_OUTPUT_TOKENS"):
        provider.complete_json("s", "u")

    provider, _ = make_provider(
        MockAnthropic(lambda _r: message_response("{}", stop_reason="model_context_window_exceeded"))
    )
    with pytest.raises(LLMTruncatedError):
        provider.complete_json("s", "u")

    provider, _ = make_provider(MockAnthropic(lambda _r: message_response("{}", stop_reason="pause_turn")))
    with pytest.raises(LLMGenerationError):
        provider.complete_json("s", "u")


def test_empty_and_malformed_payloads_are_format_errors() -> None:
    provider, _ = make_provider(MockAnthropic(lambda _r: message_response("", content=[])))
    with pytest.raises(LLMOutputFormatError):
        provider.complete_json("s", "u")

    provider, _ = make_provider(MockAnthropic(lambda _r: httpx.Response(200, text="<html>gateway</html>")))
    with pytest.raises(LLMOutputFormatError):
        provider.complete_json("s", "u")


# ----------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("status", "error_type", "message", "expected", "http_status"),
    [
        (401, "authentication_error", "invalid x-api-key", LLMCredentialsError, 502),
        (402, "billing_error", "payment required", LLMBillingError, 502),
        (400, "invalid_request_error", "Your credit balance is too low", LLMBillingError, 502),
        (400, "invalid_request_error", "bad schema", LLMRequestError, 502),
        (403, "permission_error", "not allowed", LLMPermissionError, 502),
        (404, "not_found_error", "model: claude-mock-model", LLMModelNotFoundError, 503),
        (413, "request_too_large", "too big", LLMRequestError, 502),
    ],
)
def test_non_retryable_failures_map_to_specific_errors(
    status: int, error_type: str, message: str, expected: type[Exception], http_status: int
) -> None:
    mock = MockAnthropic(lambda _r: error_response(status, error_type, message))
    provider, sleeps = make_provider(mock)
    with pytest.raises(expected) as caught:
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1 and sleeps == []
    assert llm_http_exception(caught.value).status_code == http_status
    assert "req_mock_err" in str(caught.value)


def test_model_not_found_points_at_list_models() -> None:
    provider, _ = make_provider(MockAnthropic(lambda _r: error_response(404, "not_found_error")))
    with pytest.raises(LLMModelNotFoundError, match="list-models"):
        provider.complete_json("s", "u")


def test_rate_limit_is_retried_using_retry_after_then_succeeds() -> None:
    mock = MockAnthropic(
        lambda _r: error_response(429, "rate_limit_error", headers={"retry-after": "3"}),
        ok("{}"),
    )
    provider, sleeps = make_provider(mock)
    assert provider.complete_json("s", "u") == "{}"
    assert len(mock.requests) == 2
    assert sleeps == [3.0]
    assert provider.last_usage is not None and provider.last_usage.attempts == 2


def test_rate_limit_with_long_retry_after_surfaces_with_retry_after_header() -> None:
    mock = MockAnthropic(lambda _r: error_response(429, "rate_limit_error", headers={"retry-after": "90"}))
    provider, sleeps = make_provider(mock, retry_max_wait_seconds=20)
    with pytest.raises(LLMRateLimitError) as caught:
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1 and sleeps == []
    response = llm_http_exception(caught.value)
    assert response.status_code == 429
    assert response.headers == {"Retry-After": "90"}


def test_spend_limit_429_is_billing_and_never_retried() -> None:
    mock = MockAnthropic(
        lambda _r: error_response(429, "rate_limit_error", error_code="enforced_spend_limit_reached")
    )
    provider, sleeps = make_provider(mock)
    with pytest.raises(LLMBillingError):
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1 and sleeps == []


def test_overloaded_is_retried_a_bounded_number_of_times() -> None:
    mock = MockAnthropic(lambda _r: error_response(529, "overloaded_error"))
    provider, sleeps = make_provider(mock, max_retries=2)
    with pytest.raises(LLMOverloadedError) as caught:
        provider.complete_json("s", "u")
    assert len(mock.requests) == 3  # one attempt plus two retries, never more
    assert len(sleeps) == 2 and all(0 < s <= 8 for s in sleeps)
    assert llm_http_exception(caught.value).status_code == 503


def test_zero_retries_means_a_single_request() -> None:
    mock = MockAnthropic(lambda _r: error_response(529, "overloaded_error"))
    provider, _ = make_provider(mock, max_retries=0)
    with pytest.raises(LLMOverloadedError):
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1


def test_x_should_retry_false_stops_retries_on_server_errors() -> None:
    mock = MockAnthropic(lambda _r: error_response(500, "api_error", headers={"x-should-retry": "false"}))
    provider, sleeps = make_provider(mock)
    with pytest.raises(LLMGenerationError):
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1 and sleeps == []


def test_server_error_recovers_on_retry() -> None:
    mock = MockAnthropic(lambda _r: error_response(500, "api_error"), ok("{}"))
    provider, sleeps = make_provider(mock)
    assert provider.complete_json("s", "u") == "{}"
    assert len(mock.requests) == 2 and len(sleeps) == 1


def test_gateway_timeout_status_maps_to_timeout_error() -> None:
    mock = MockAnthropic(lambda _r: error_response(504, "timeout_error", headers={"x-should-retry": "false"}))
    provider, _ = make_provider(mock)
    with pytest.raises(LLMTimeoutError) as caught:
        provider.complete_json("s", "u")
    assert llm_http_exception(caught.value).status_code == 504


def test_read_timeout_is_not_retried_to_avoid_duplicate_billing() -> None:
    mock = MockAnthropic(lambda request: httpx.ReadTimeout("slow", request=request))
    provider, sleeps = make_provider(mock, max_retries=3)
    with pytest.raises(LLMTimeoutError, match="duplicate"):
        provider.complete_json("s", "u")
    assert len(mock.requests) == 1 and sleeps == []


def test_connection_errors_are_retried_then_succeed() -> None:
    mock = MockAnthropic(lambda request: httpx.ConnectError("refused", request=request), ok("{}"))
    provider, sleeps = make_provider(mock)
    assert provider.complete_json("s", "u") == "{}"
    assert len(mock.requests) == 2 and len(sleeps) == 1


def test_persistent_connection_failure_is_reported_after_bounded_retries() -> None:
    mock = MockAnthropic(lambda request: httpx.ConnectError("refused", request=request))
    provider, _ = make_provider(mock, max_retries=2)
    with pytest.raises(LLMOverloadedError, match="connect"):
        provider.complete_json("s", "u")
    assert len(mock.requests) == 3


# ----------------------------------------------------------------------------- secrecy


def test_api_key_never_appears_in_repr_or_error_messages() -> None:
    provider, _ = make_provider(MockAnthropic(ok()))
    assert KEY not in repr(provider) and KEY not in str(provider)

    echoing = MockAnthropic(
        lambda _r: error_response(400, "invalid_request_error", f"bad request for key {KEY} in header")
    )
    provider, _ = make_provider(echoing)
    with pytest.raises(LLMRequestError) as caught:
        provider.complete_json("s", "u")
    assert KEY not in str(caught.value)
    assert "***" in str(caught.value)


def test_api_key_is_not_in_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("DEBUG")
    mock = MockAnthropic(lambda _r: error_response(529, "overloaded_error"), ok(json.dumps(GOOD_ANSWER)))
    provider, _ = make_provider(mock)
    provider.generate_grounded_answer(question="Q?", evidence_items=EVIDENCE)
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert KEY not in logged
    assert "agreement.pdf" not in logged and "30 calendar days" not in logged
    assert "input_tokens=321" in logged


# ----------------------------------------------------------------------------- configuration


def test_construction_validates_configuration() -> None:
    with pytest.raises(LLMCredentialsError):
        AnthropicLLMProvider(api_key=None, model_name="m")
    with pytest.raises(LLMCredentialsError):
        AnthropicLLMProvider(api_key=SecretStr("  "), model_name="m")
    with pytest.raises(LLMUnavailableError, match="https"):
        AnthropicLLMProvider(api_key=SecretStr(KEY), model_name="m", base_url="http://example.com")
    with pytest.raises(LLMUnavailableError, match="ANTHROPIC_EFFORT"):
        AnthropicLLMProvider(api_key=SecretStr(KEY), model_name="m", effort="extreme")
    with pytest.raises(LLMUnavailableError, match="ANTHROPIC_THINKING"):
        AnthropicLLMProvider(api_key=SecretStr(KEY), model_name="m", thinking="always")
    # Plain http is acceptable only for a loopback test gateway.
    AnthropicLLMProvider(api_key=SecretStr(KEY), model_name="m", base_url="http://127.0.0.1:9000")


def test_missing_model_is_an_explicit_configuration_error() -> None:
    provider = AnthropicLLMProvider(api_key=SecretStr(KEY), model_name=None)
    with pytest.raises(LLMUnavailableError, match="LLM_MODEL"):
        provider.identity  # noqa: B018
    with pytest.raises(LLMUnavailableError, match="list-models"):
        provider.complete_json("s", "u")


def test_factory_builds_from_settings_and_never_guesses_a_model() -> None:
    config = Settings(
        _env_file=None,
        llm_provider="anthropic",
        EVIDENCEDESK_LLM_API_KEY=KEY,
        llm_model="claude-mock-model",
        anthropic_workspace_id="wrkspc_mock_1",
        anthropic_effort="low",
    )
    provider = build_llm_provider(config)
    assert isinstance(provider, AnthropicLLMProvider)
    assert provider.identity.model_name == "claude-mock-model"
    assert KEY not in repr(config) and KEY not in repr(provider)

    no_model = Settings(_env_file=None, llm_provider="anthropic", EVIDENCEDESK_LLM_API_KEY=KEY)
    with pytest.raises(LLMUnavailableError, match="LLM_MODEL"):
        build_llm_provider(no_model)
    assert build_anthropic_provider(no_model, require_model=False) is not None

    no_key = Settings(_env_file=None, llm_provider="anthropic", llm_model="claude-mock-model")
    with pytest.raises(LLMCredentialsError):
        build_llm_provider(no_key)


# ----------------------------------------------------------------------------- models API


def test_list_models_paginates_and_is_a_metadata_call() -> None:
    page_one = httpx.Response(
        200,
        json={
            "data": [
                {
                    "id": "claude-mock-a",
                    "display_name": "Mock A",
                    "lifecycle": "active",
                    "max_input_tokens": 1000000,
                    "max_tokens": 128000,
                    "capabilities": {"structured_outputs": {"supported": True}},
                },
                {"id": "claude-mock-b"},
                {"no_id": True},
            ],
            "has_more": True,
            "last_id": "claude-mock-b",
        },
    )
    page_two = httpx.Response(200, json={"data": [{"id": "claude-mock-c"}], "has_more": False, "last_id": "claude-mock-c"})
    mock = MockAnthropic(lambda _r: page_one, lambda _r: page_two)
    provider, _ = make_provider(mock, model_name=None)

    models = provider.list_models()
    assert [m.id for m in models] == ["claude-mock-a", "claude-mock-b", "claude-mock-c"]
    assert models[0].structured_outputs is True and models[0].max_output_tokens == 128000
    assert models[1].structured_outputs is None
    assert all(request.method == "GET" and request.url.path == "/v1/models" for request in mock.requests)
    assert mock.requests[1].url.params["after_id"] == "claude-mock-b"
    assert mock.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert all(not request.content for request in mock.requests)


def test_list_models_reports_auth_failure_clearly() -> None:
    provider, _ = make_provider(MockAnthropic(lambda _r: error_response(401, "authentication_error")), model_name=None)
    with pytest.raises(LLMCredentialsError, match="EVIDENCEDESK_LLM_API_KEY"):
        provider.list_models()
