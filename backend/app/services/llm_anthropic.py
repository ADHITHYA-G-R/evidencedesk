"""Native Anthropic Messages API provider.

Sends only the prompt it is given; it never invents answers. The API key is read from
``EVIDENCEDESK_LLM_API_KEY`` by the caller, held as a ``SecretStr`` and used only to build the
``Authorization`` header. It is excluded from ``repr`` and scrubbed from every error message.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import SecretStr

from app.core.config import Settings
from app.core.external_requests import guarded_transport
from app.services.llm import (
    GROUNDED_ANSWER_SCHEMA,
    LLMBillingError,
    LLMCredentialsError,
    LLMGenerationError,
    LLMModelIdentity,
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
    LLMUsage,
    PromptEvidenceItem,
    RawGroundedLLMResponse,
    _is_loopback_url,
    build_grounded_prompts,
    parse_grounded_json,
)

logger = logging.getLogger(__name__)

VALID_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
VALID_THINKING_MODES = frozenset({"adaptive", "between_tools", "disabled"})

# Keeps non-streaming requests well inside the API's long-request limits.
_MAX_TOKENS_CAP = 32_000
_MAX_BACKOFF_SECONDS = 8.0
_BASE_BACKOFF_SECONDS = 0.5
_MAX_MODEL_PAGES = 5
_ERROR_DETAIL_LIMIT = 300
_RETRYABLE_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_SPEND_CAP_ERROR_CODE = "enforced_spend_limit_reached"
_BILLING_HINTS = ("credit balance", "spend limit", "billing", "usage limit")


@dataclass(frozen=True, slots=True)
class AnthropicModelInfo:
    id: str
    display_name: str | None
    lifecycle: str | None
    max_input_tokens: int | None
    max_output_tokens: int | None
    structured_outputs: bool | None


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class AnthropicLLMProvider:
    """Calls ``POST {base_url}/v1/messages`` (and ``GET /v1/models``) with bounded retries."""

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model_name: str | None,
        base_url: str = "https://api.anthropic.com",
        api_version: str = "2026-10-21",
        workspace_id: str | None = None,
        timeout_seconds: float = 60.0,
        max_output_tokens: int = 1000,
        thinking_headroom_tokens: int = 8000,
        effort: str | None = None,
        thinking: str | None = None,
        structured_outputs: bool = True,
        max_retries: int = 2,
        retry_max_wait_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        cleaned_url = base_url.strip().rstrip("/")
        if not cleaned_url:
            raise LLMUnavailableError("ANTHROPIC_BASE_URL cannot be empty.")
        parsed_loopback = _is_loopback_url(cleaned_url)
        if not parsed_loopback and not cleaned_url.lower().startswith("https://"):
            raise LLMUnavailableError(
                "ANTHROPIC_BASE_URL must use https:// unless it points at a loopback address."
            )
        if api_key is None or not api_key.get_secret_value().strip():
            if api_key is not None or not parsed_loopback:
                raise LLMCredentialsError(
                    "EVIDENCEDESK_LLM_API_KEY is required for the Anthropic provider."
                )
        if not api_version.strip():
            raise LLMUnavailableError("ANTHROPIC_API_VERSION cannot be empty.")
        effort = effort.strip().lower() if effort and effort.strip() else None
        if effort is not None and effort not in VALID_EFFORTS:
            raise LLMUnavailableError(
                f"ANTHROPIC_EFFORT must be one of {sorted(VALID_EFFORTS)}."
            )
        thinking = thinking.strip().lower() if thinking and thinking.strip() else None
        if thinking is not None and thinking not in VALID_THINKING_MODES:
            raise LLMUnavailableError(
                f"ANTHROPIC_THINKING must be one of {sorted(VALID_THINKING_MODES)}."
            )

        self._api_key = api_key
        self._model_name = model_name.strip() if model_name and model_name.strip() else None
        self._base_url = cleaned_url
        self._api_version = api_version.strip()
        self._workspace_id = workspace_id.strip() if workspace_id and workspace_id.strip() else None
        self._timeout_seconds = timeout_seconds
        self._max_output_tokens = max_output_tokens
        self._thinking_headroom_tokens = max(0, thinking_headroom_tokens)
        self._effort = effort
        self._thinking = thinking
        self._structured_outputs = structured_outputs
        self._max_retries = max(0, max_retries)
        self._retry_max_wait_seconds = max(0.0, retry_max_wait_seconds)
        self._transport = transport
        self._sleep = sleep
        self.last_usage: LLMUsage | None = None

    def __repr__(self) -> str:
        return (
            f"AnthropicLLMProvider(base_url={self._base_url!r}, "
            f"model={self._model_name!r}, api_key='***')"
        )

    @property
    def identity(self) -> LLMModelIdentity:
        return LLMModelIdentity(provider="anthropic", model_name=self._require_model())

    def _require_model(self) -> str:
        if self._model_name is None:
            raise LLMUnavailableError(
                "LLM_MODEL must be set when LLM_PROVIDER='anthropic'. "
                "Run 'python -m app.cli list-models' to see the models your key can use."
            )
        return self._model_name

    # ------------------------------------------------------------------ public API

    def generate_grounded_answer(
        self,
        *,
        question: str,
        evidence_items: Sequence[PromptEvidenceItem],
    ) -> RawGroundedLLMResponse:
        system_prompt, user_prompt = build_grounded_prompts(
            question=question,
            evidence_items=evidence_items,
        )
        raw = self.complete_json(
            system_prompt,
            user_prompt,
            json_schema=GROUNDED_ANSWER_SCHEMA,
        )
        return parse_grounded_json(raw)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """One Messages API call; returns the concatenated text blocks (thinking is dropped)."""
        model = self._require_model()
        budget = max_output_tokens or self._max_output_tokens
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": min(budget + self._thinking_headroom_tokens, _MAX_TOKENS_CAP),
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        output_config: dict[str, Any] = {}
        if json_schema is not None and self._structured_outputs:
            output_config["format"] = {"type": "json_schema", "schema": json_schema}
        if self._effort is not None:
            output_config["effort"] = self._effort
        if output_config:
            payload["output_config"] = output_config
        if self._thinking is not None:
            payload["thinking"] = {"type": self._thinking}

        response, attempts = self._send("POST", "/v1/messages", json_body=payload)
        body = self._decode_json(response)
        usage = self._record_usage(model, response, body, attempts)

        stop_reason = usage.stop_reason
        if stop_reason == "refusal":
            raise LLMRefusalError(
                "Claude declined to answer this request (stop_reason=refusal). "
                "Review the question and retrieved passages, or try a different model."
            )
        if stop_reason in ("max_tokens", "model_context_window_exceeded"):
            raise LLMTruncatedError(
                f"The model response was cut off (stop_reason={stop_reason}). "
                "Increase LLM_MAX_OUTPUT_TOKENS or INVESTIGATION_LLM_MAX_OUTPUT_TOKENS, "
                "or ANTHROPIC_THINKING_HEADROOM_TOKENS."
            )
        if stop_reason not in (None, "end_turn", "stop_sequence"):
            raise LLMGenerationError(
                f"The model stopped unexpectedly (stop_reason={stop_reason})."
            )

        content = body.get("content")
        if not isinstance(content, list):
            raise LLMOutputFormatError("Anthropic returned a malformed Messages payload.")
        text = "".join(
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
        if not text.strip():
            raise LLMOutputFormatError("Anthropic returned no text content.")
        return text

    def list_models(self) -> list[AnthropicModelInfo]:
        """Models the configured key can use. A metadata call; it performs no inference."""
        models: list[AnthropicModelInfo] = []
        after_id: str | None = None
        for _ in range(_MAX_MODEL_PAGES):
            params: dict[str, Any] = {"limit": 1000}
            if after_id:
                params["after_id"] = after_id
            response, _attempts = self._send("GET", "/v1/models", params=params)
            body = self._decode_json(response)
            data = body.get("data")
            if not isinstance(data, list):
                raise LLMOutputFormatError("Anthropic returned a malformed models payload.")
            for item in data:
                if not isinstance(item, dict) or not isinstance(item.get("id"), str):
                    continue
                capabilities = item.get("capabilities")
                structured = None
                if isinstance(capabilities, dict):
                    block = capabilities.get("structured_outputs")
                    if isinstance(block, dict) and isinstance(block.get("supported"), bool):
                        structured = block["supported"]
                models.append(
                    AnthropicModelInfo(
                        id=item["id"],
                        display_name=item.get("display_name")
                        if isinstance(item.get("display_name"), str)
                        else None,
                        lifecycle=item.get("lifecycle")
                        if isinstance(item.get("lifecycle"), str)
                        else None,
                        max_input_tokens=_int_or_none(item.get("max_input_tokens")),
                        max_output_tokens=_int_or_none(item.get("max_tokens")),
                        structured_outputs=structured,
                    )
                )
            last_id = body.get("last_id")
            if body.get("has_more") is True and isinstance(last_id, str) and last_id:
                after_id = last_id
            else:
                break
        return models

    # ------------------------------------------------------------------ transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "anthropic-version": self._api_version,
            "content-type": "application/json",
        }
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value().strip()}"
        if self._workspace_id:
            headers["anthropic-workspace-id"] = self._workspace_id
        return headers

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self._timeout_seconds, connect=min(10.0, self._timeout_seconds))

    def _send(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[httpx.Response, int]:
        """Send with bounded retries; returns the successful response and the attempt count.

        Only failures where a retry cannot duplicate billed work are retried: connection
        errors (nothing was sent) and responses whose status marks them transient. A read
        timeout is not retried because the request may already have been processed.
        """
        url = f"{self._base_url}{path}"
        attempt = 0
        with httpx.Client(timeout=self._timeout(), transport=guarded_transport(self._transport)) as client:
            while True:
                attempt += 1
                try:
                    response = client.request(
                        method, url, headers=self._headers(), json=json_body, params=params
                    )
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    if attempt <= self._max_retries:
                        delay = self._backoff(attempt)
                        logger.warning(
                            "Anthropic connection failed (%s); retry %d/%d in %.1fs",
                            type(exc).__name__,
                            attempt,
                            self._max_retries,
                            delay,
                        )
                        self._sleep(delay)
                        continue
                    raise LLMOverloadedError(
                        "Could not connect to the Anthropic API "
                        f"({type(exc).__name__}). Check network access and ANTHROPIC_BASE_URL."
                    ) from None
                except httpx.TimeoutException as exc:
                    raise LLMTimeoutError(
                        f"The Anthropic API did not respond within {self._timeout_seconds:g}s "
                        "(LLM_TIMEOUT_SECONDS). The request was not retried to avoid duplicate "
                        "charges."
                    ) from exc
                except httpx.HTTPError as exc:
                    raise LLMGenerationError(
                        f"Anthropic request failed: {type(exc).__name__}."
                    ) from None

                if response.status_code < 400:
                    return response, attempt

                delay = self._retry_delay(response, attempt)
                if delay is not None and attempt <= self._max_retries:
                    logger.warning(
                        "Anthropic returned HTTP %d (request_id=%s); retry %d/%d in %.1fs",
                        response.status_code,
                        response.headers.get("request-id"),
                        attempt,
                        self._max_retries,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise self._error_for(response)

    def _backoff(self, attempt: int) -> float:
        base = min(_MAX_BACKOFF_SECONDS, _BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)))
        return min(self._retry_max_wait_seconds, base * (0.75 + 0.25 * random.random()))

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float | None:
        """Seconds to wait before retrying, or ``None`` when the failure must not be retried."""
        status = response.status_code
        if status not in _RETRYABLE_STATUSES:
            return None
        if response.headers.get("x-should-retry", "").strip().lower() == "false":
            return None
        if status == 429 and self._error_code(response) == _SPEND_CAP_ERROR_CODE:
            return None
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                wait = float(retry_after)
            except ValueError:
                wait = None
            if wait is not None and wait >= 0:
                # Waiting longer than the configured ceiling would stall the request.
                return wait if wait <= self._retry_max_wait_seconds else None
        return self._backoff(attempt)

    # ------------------------------------------------------------------ error mapping

    def _scrub(self, text: str) -> str:
        if self._api_key is not None:
            secret = self._api_key.get_secret_value().strip()
            if secret:
                text = text.replace(secret, "***")
        return text

    @staticmethod
    def _error_payload(response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError:
            return {}
        error = body.get("error") if isinstance(body, dict) else None
        return error if isinstance(error, dict) else {}

    def _error_code(self, response: httpx.Response) -> str | None:
        details = self._error_payload(response).get("details")
        code = details.get("error_code") if isinstance(details, dict) else None
        return code if isinstance(code, str) else None

    def _error_for(self, response: httpx.Response) -> Exception:
        status = response.status_code
        error = self._error_payload(response)
        raw_message = error.get("message") if isinstance(error.get("message"), str) else ""
        detail = self._scrub(raw_message.strip())[:_ERROR_DETAIL_LIMIT]
        suffix = f" Detail: {detail}" if detail else ""
        request_id = response.headers.get("request-id")
        ref = f" (request id {request_id})" if request_id else ""
        lowered = raw_message.lower()

        if status == 401:
            return LLMCredentialsError(
                f"Anthropic rejected the API key (HTTP 401){ref}. "
                f"Check EVIDENCEDESK_LLM_API_KEY.{suffix}"
            )
        if status == 402 or (status == 400 and any(h in lowered for h in _BILLING_HINTS)):
            return LLMBillingError(
                f"Anthropic reports a billing problem (HTTP {status}){ref}: add credits or "
                f"raise the spend limit.{suffix}"
            )
        if status == 403:
            return LLMPermissionError(
                f"The API key is not permitted to use this model or workspace (HTTP 403){ref}. "
                f"Check ANTHROPIC_WORKSPACE_ID and the key's permissions.{suffix}"
            )
        if status == 404:
            model = self._model_name or "(unset)"
            return LLMModelNotFoundError(
                f"Model '{model}' was not found or is not enabled for this API key "
                f"(HTTP 404){ref}. Run 'python -m app.cli list-models' and set LLM_MODEL.{suffix}"
            )
        if status == 429:
            if self._error_code(response) == _SPEND_CAP_ERROR_CODE:
                return LLMBillingError(
                    f"The Anthropic spend limit has been reached{ref}. Raise the limit or wait "
                    "for it to reset."
                )
            err = LLMRateLimitError(
                f"Anthropic rate limit reached (HTTP 429){ref}. Wait a moment and try again."
            )
            try:
                err.retry_after_seconds = float(response.headers.get("retry-after", ""))
            except ValueError:
                err.retry_after_seconds = None
            return err
        if status == 529:
            return LLMOverloadedError(
                f"Anthropic is temporarily overloaded (HTTP 529){ref}. Try again shortly."
            )
        if status == 504:
            return LLMTimeoutError(f"Anthropic timed out processing the request (HTTP 504){ref}.")
        if status in (413, 400, 422):
            return LLMRequestError(
                f"Anthropic rejected the request (HTTP {status}){ref}.{suffix}"
            )
        if status >= 500:
            return LLMGenerationError(
                f"Anthropic reported a server error (HTTP {status}){ref}. Try again later."
            )
        return LLMGenerationError(f"Anthropic returned HTTP {status}{ref}.{suffix}")

    # ------------------------------------------------------------------ response handling

    @staticmethod
    def _decode_json(response: httpx.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as exc:
            raise LLMOutputFormatError("Anthropic returned a non-JSON response body.") from exc
        if not isinstance(body, dict):
            raise LLMOutputFormatError("Anthropic returned an unexpected response body.")
        return body

    def _record_usage(
        self,
        model: str,
        response: httpx.Response,
        body: dict[str, Any],
        attempts: int,
    ) -> LLMUsage:
        raw_usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        details = raw_usage.get("output_tokens_details")
        thinking_tokens = (
            _int_or_none(details.get("thinking_tokens")) if isinstance(details, dict) else None
        )
        stop_reason = body.get("stop_reason")
        usage = LLMUsage(
            provider="anthropic",
            model=body["model"] if isinstance(body.get("model"), str) else model,
            request_id=response.headers.get("request-id")
            or (body.get("request_id") if isinstance(body.get("request_id"), str) else None),
            input_tokens=_int_or_none(raw_usage.get("input_tokens")),
            output_tokens=_int_or_none(raw_usage.get("output_tokens")),
            cache_creation_input_tokens=_int_or_none(raw_usage.get("cache_creation_input_tokens")),
            cache_read_input_tokens=_int_or_none(raw_usage.get("cache_read_input_tokens")),
            thinking_tokens=thinking_tokens,
            stop_reason=stop_reason if isinstance(stop_reason, str) else None,
            attempts=attempts,
        )
        self.last_usage = usage
        logger.info(
            "Anthropic call model=%s request_id=%s input_tokens=%s output_tokens=%s "
            "thinking_tokens=%s stop_reason=%s attempts=%d",
            usage.model,
            usage.request_id,
            usage.input_tokens,
            usage.output_tokens,
            usage.thinking_tokens,
            usage.stop_reason,
            usage.attempts,
        )
        return usage


def build_anthropic_provider(
    app_settings: Settings,
    *,
    require_model: bool = True,
) -> AnthropicLLMProvider:
    """Create the provider from settings; ``require_model=False`` supports model listing."""
    if require_model and not (app_settings.llm_model and app_settings.llm_model.strip()):
        raise LLMUnavailableError(
            "LLM_MODEL must be set when LLM_PROVIDER='anthropic'. "
            "Run 'python -m app.cli list-models' to see the models your key can use."
        )
    return AnthropicLLMProvider(
        api_key=app_settings.llm_api_key,
        model_name=app_settings.llm_model,
        base_url=app_settings.anthropic_base_url,
        api_version=app_settings.anthropic_api_version,
        workspace_id=app_settings.anthropic_workspace_id,
        timeout_seconds=app_settings.llm_timeout_seconds,
        max_output_tokens=app_settings.llm_max_output_tokens,
        thinking_headroom_tokens=app_settings.anthropic_thinking_headroom_tokens,
        effort=app_settings.anthropic_effort,
        thinking=app_settings.anthropic_thinking,
        structured_outputs=app_settings.anthropic_structured_outputs,
        max_retries=app_settings.llm_max_retries,
        retry_max_wait_seconds=app_settings.llm_retry_max_wait_seconds,
    )
