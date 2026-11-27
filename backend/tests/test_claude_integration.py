"""Claude provider integration through the real API, verification and persistence layers.

The Anthropic endpoint is replaced by ``httpx.MockTransport`` (a mock, never the real service)
and the documents are small synthetic text files. These tests prove that EvidenceDesk wires,
verifies, restricts and reports correctly around a provider response. They do not measure model
quality; that requires the live evaluation in ``evaluation/run_live_eval.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from starlette.testclient import TestClient

from app.api import system as system_api
from app.api.deps import get_current_principal
from app.core.config import settings
from app.main import app
from app.services import auth as auth_service
from app.services import investigation_analysis
from app.services import qa as qa_service
from app.services.access import Principal
from app.services.embeddings import EmbeddingModelIdentity
from app.services.llm_anthropic import AnthropicLLMProvider
from tests.sprint2_support import ApiEnv, build_api_env, make_pdf
from tests.test_anthropic_provider import KEY, MockAnthropic, error_response, message_response

POLICY = (
    "Travel Policy v3, effective 1 January 2026, approved by the Board: the Tier 1 hotel limit "
    "is INR 6,500 per night before tax."
)
MINUTES = (
    "Finance Committee minutes of 14 February 2026: a proposal to raise the Tier 1 hotel limit to "
    "INR 7,200 per night was discussed and deferred. It was not approved."
)
CONTRACTOR = (
    "Contractor agreement clause 9: contractors are not covered by the Travel Policy unless this "
    "agreement incorporates it."
)

_EVIDENCE_RE = re.compile(r'<evidence id="(E\d+)" document="([^"]+)"[^>]*>\n(.*?)\n</evidence>', re.S)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def _upload(client: TestClient, name: str, text: str, headers: dict | None = None, **form: str) -> str:
    response = client.post(
        "/documents",
        headers=headers or {},
        files={"file": (name, text.encode("utf-8"), "text/plain")},
        data=form,
    )
    assert response.status_code == 201, response.text
    doc_id = response.json()["id"]
    assert client.post(f"/documents/{doc_id}/process", headers=headers or {}).status_code == 200
    return doc_id


def _evidence(request: httpx.Request) -> dict[str, tuple[str, str]]:
    content = json.loads(request.content.decode("utf-8"))["messages"][0]["content"]
    return {m.group(2): (m.group(1), m.group(3)) for m in _EVIDENCE_RE.finditer(content)}


def _install(monkeypatch: pytest.MonkeyPatch, mock: MockAnthropic) -> AnthropicLLMProvider:
    provider = AnthropicLLMProvider(
        api_key=SecretStr(KEY),
        model_name="claude-mock-model",
        transport=mock.transport,
        sleep=lambda _s: None,
    )
    monkeypatch.setattr(qa_service, "build_llm_provider", lambda _s: provider)
    monkeypatch.setattr(investigation_analysis, "build_llm_provider", lambda _s: provider)
    return provider


def _answer(evidence_id: str, quote: str, **overrides) -> dict:  # noqa: ANN003
    return {
        "answer": "The Tier 1 hotel limit is INR 6,500 per night before tax.",
        "answer_status": "answered",
        "cited_evidence_ids": [evidence_id],
        "supporting_quotes": [{"evidence_id": evidence_id, "quote": quote}],
        "uncertainty_or_gaps": None,
        "warnings": [],
        **overrides,
    }


def _reply(payload: dict):  # noqa: ANN202
    return lambda _request: message_response(json.dumps(payload))


# ------------------------------------------------------------------------------ QA


def test_qa_with_claude_mock_is_verified_and_persists_usage_without_leaking_the_key(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        evidence_id, _ = _evidence(request)["policy.txt"]
        return message_response(json.dumps(_answer(evidence_id, "Tier 1 hotel limit is INR 6,500 per night")))

    mock = MockAnthropic(handler)
    _install(monkeypatch, mock)
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)
        qa = client.post("/qa", json={"question": "What is the Tier 1 hotel limit?", "document_ids": [doc_id]})
        assert qa.status_code == 200, qa.text
        body = qa.json()
        assert body["answer_status"] == "answered"
        assert body["verification_passed"] is True
        assert body["llm_model"] == {"provider": "anthropic", "model_name": "claude-mock-model"}
        assert body["citations"][0]["filename"] == "policy.txt"
        assert KEY not in qa.text and "Bearer" not in qa.text

        inv = client.post("/investigations", json={"title": "Hotel limits", "document_ids": [doc_id]}).json()
        detail = client.post(f"/investigations/{inv['id']}/questions", json={"question": "Tier 1 hotel limit?"})
        assert detail.status_code == 200, detail.text
        entry = detail.json()["entries"][0]
        usage = entry["coverage"]["provider_usage"]
        assert usage["provider"] == "anthropic"
        assert (usage["input_tokens"], usage["output_tokens"]) == (321, 45)
        assert usage["request_id"] == "req_mock_123"
        assert KEY not in detail.text
        # Usage metadata never carries prompts or document text.
        assert "hotel" not in json.dumps(usage).lower()

    assert len(mock.requests) == 2
    assert mock.requests[0].headers["authorization"] == f"Bearer {KEY}"


def test_qa_rejects_fabricated_citations_and_quotes_from_the_model(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        evidence_id, _ = _evidence(request)["policy.txt"]
        return message_response(
            json.dumps(
                _answer(
                    evidence_id,
                    "the limit was raised to INR 9,000 per night",
                    cited_evidence_ids=[evidence_id, "E42"],
                )
            )
        )

    _install(monkeypatch, MockAnthropic(handler))
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)
        body = client.post("/qa", json={"question": "Tier 1 hotel limit?", "document_ids": [doc_id]}).json()

    assert body["verification_passed"] is False
    assert body["rejected_evidence_ids"] == ["E42"]
    assert any(not check["verified"] for check in body["quote_checks"])


def test_qa_downgrades_an_answer_with_no_valid_citation(env: ApiEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _answer("E77", "anything", cited_evidence_ids=["E77"], supporting_quotes=[])
    _install(monkeypatch, MockAnthropic(_reply(payload)))
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)
        body = client.post("/qa", json={"question": "Tier 1 hotel limit?", "document_ids": [doc_id]}).json()
    assert body["answer_status"] == "insufficient_evidence"
    assert body["verification_passed"] is False


def test_qa_without_matching_evidence_does_not_call_the_provider(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = MockAnthropic(_reply(_answer("E1", "x")))
    _install(monkeypatch, mock)
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)
        body = client.post(
            "/qa", json={"question": "zebra xylophone quasar", "document_ids": [doc_id]}
        ).json()
    assert body["answer_status"] == "insufficient_evidence"
    assert mock.requests == []


@pytest.mark.parametrize(
    ("response", "status", "retry_after", "fragment"),
    [
        (error_response(429, "rate_limit_error", headers={"retry-after": "90"}), 429, "90", "rate limit"),
        (error_response(401, "authentication_error"), 502, None, "API key"),
        (error_response(402, "billing_error"), 502, None, "billing"),
        (error_response(403, "permission_error"), 502, None, "not permitted"),
        (error_response(404, "not_found_error"), 503, None, "list-models"),
        (error_response(504, "timeout_error", headers={"x-should-retry": "false"}), 504, None, "timed out"),
        (message_response("", stop_reason="refusal", content=[]), 502, None, "declined"),
        (message_response('{"answer": "cut', stop_reason="max_tokens"), 502, None, "cut off"),
        (message_response("not json"), 502, None, "valid JSON"),
    ],
)
def test_provider_failures_become_clear_api_errors(
    env: ApiEnv,
    monkeypatch: pytest.MonkeyPatch,
    response: httpx.Response,
    status: int,
    retry_after: str | None,
    fragment: str,
) -> None:
    _install(monkeypatch, MockAnthropic(lambda _r: response))
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)
        result = client.post("/qa", json={"question": "Tier 1 hotel limit?", "document_ids": [doc_id]})

    assert result.status_code == status, result.text
    assert fragment.lower() in result.json()["detail"].lower()
    assert result.headers.get("retry-after") == retry_after
    assert KEY not in result.text


# ------------------------------------------------------------------------------ analysis


def _analysis_payload(evidence: dict[str, tuple[str, str]]) -> dict:
    policy_id, _ = evidence["policy.txt"]
    minutes_id, _ = evidence["minutes.txt"]
    contractor_id, _ = evidence["contractor.txt"]
    return {
        "findings": [
            {
                "title": "Proposed hotel limit differs from the approved limit",
                "category": "Amount_Conflict",
                "severity": "Medium",
                "finding_status": "Potential_Risk",
                "explanation": (
                    "The policy sets INR 6,500; minutes record a proposal for INR 7,200 that was "
                    "deferred. Inference: staff may be quoting the unapproved figure."
                ),
                "supporting_evidence": [{"evidence_id": policy_id, "quote": "hotel limit is INR 6,500 per night"}],
                "contradicting_evidence": [{"evidence_id": minutes_id, "quote": "It was not approved."}],
                "uncertainty": "The minutes do not say whether a later approval exists.",
                "recommended_action": "Confirm the figure with the policy owner.",
            },
            {
                "title": "Contractors may fall outside the travel policy",
                "category": "contractual_discrepancy",
                "severity": "low",
                "finding_status": "inference",
                "explanation": "Clause 9 limits the policy to contractors whose agreement incorporates it.",
                "supporting_evidence": [{"evidence_id": contractor_id, "quote": "unless this agreement incorporates it"}],
                "contradicting_evidence": [],
                "uncertainty": "Whether each contractor agreement incorporates the policy is not shown.",
                "recommended_action": "Check individual contractor agreements.",
            },
            {
                "title": "Invented board resolution",
                "category": "missing_evidence",
                "severity": "high",
                "finding_status": "potential_risk",
                "explanation": "A resolution of 2 March 2026 raised the limit.",
                "supporting_evidence": [{"evidence_id": policy_id, "quote": "resolution of 2 March 2026 raised the limit"}],
                "contradicting_evidence": [],
                "uncertainty": "",
                "recommended_action": "",
            },
            {
                "title": "Cites an evidence ID that was never supplied",
                "category": "date_conflict",
                "severity": "medium",
                "finding_status": "potential_risk",
                "explanation": "Dates differ.",
                "supporting_evidence": [{"evidence_id": "E99", "quote": "effective 1 January 2026"}],
                "contradicting_evidence": [],
                "uncertainty": "",
                "recommended_action": "",
            },
            {
                "title": "Quotes the right passage but states a figure it does not contain",
                "category": "financial_anomaly",
                "severity": "medium",
                "finding_status": "potential_risk",
                "explanation": "The policy limit is INR 6,900 per night.",
                "supporting_evidence": [{"evidence_id": policy_id, "quote": "Tier 1 hotel limit"}],
                "contradicting_evidence": [],
                "uncertainty": "",
                "recommended_action": "",
            },
        ],
        "coverage_notes": "Reviewed only the supplied passages.",
    }


def test_analysis_with_claude_mock_makes_one_request_and_keeps_only_verified_findings(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = MockAnthropic(lambda request: message_response(json.dumps(_analysis_payload(_evidence(request)))))
    _install(monkeypatch, mock)
    with TestClient(app) as client:
        ids = [_upload(client, "policy.txt", POLICY), _upload(client, "minutes.txt", MINUTES), _upload(client, "contractor.txt", CONTRACTOR)]
        inv = client.post("/investigations", json={"title": "Hotel limits", "document_ids": ids}).json()
        response = client.post(f"/investigations/{inv['id']}/analyze", json={"focus": "approved vs proposed limits"})
        assert response.status_code == 200, response.text
        entry = response.json()["entries"][-1]
        findings = {f["title"]: f for f in response.json()["findings"]}

    assert len(mock.requests) == 1
    body = mock.body()
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "UNTRUSTED DOCUMENT DATA" in body["system"]
    assert "temperature" not in body

    # Mixed-case enum values were normalized rather than rejected.
    kept = findings["Proposed hotel limit differs from the approved limit"]
    assert (kept["category"], kept["severity"], kept["finding_status"]) == ("amount_conflict", "medium", "potential_risk")
    assert kept["verification_passed"] is True
    assert "Contractors may fall outside the travel policy" in findings

    # Fabricated quote, unsupplied evidence ID: rejected. Wrong figure: kept but marked unverified.
    assert "Invented board resolution" not in findings
    assert "Cites an evidence ID that was never supplied" not in findings
    wrong_figure = findings["Quotes the right passage but states a figure it does not contain"]
    assert wrong_figure["verification_passed"] is False
    assert any("6,900" in warning for warning in wrong_figure["warnings"])

    coverage = entry["coverage"]
    assert coverage["provider_requests"] == 1
    assert coverage["provider_usage"]["output_tokens"] == 45
    assert coverage["exhaustive"] is False
    assert KEY not in response.text


def test_analysis_rate_limit_surfaces_retry_after(env: ApiEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, MockAnthropic(lambda _r: error_response(429, "rate_limit_error", headers={"retry-after": "75"})))
    with TestClient(app) as client:
        ids = [_upload(client, "policy.txt", POLICY)]
        inv = client.post("/investigations", json={"title": "x", "document_ids": ids}).json()
        response = client.post(f"/investigations/{inv['id']}/analyze", json={})
    assert response.status_code == 429
    assert response.headers["retry-after"] == "75"


# ------------------------------------------------------------------------------ authorization


@pytest.mark.real_auth
def test_only_passages_the_user_may_read_are_sent_to_the_provider(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    password = "correct-horse-battery"
    with env.session_factory() as session:
        auth_service.create_user(session, username="fin1", password=password, role="analyst", department="Finance")
        auth_service.create_user(session, username="ops1", password=password, role="analyst", department="Operations")

    def handler(request: httpx.Request) -> httpx.Response:
        evidence = _evidence(request)
        evidence_id, _ = next(iter(evidence.values()))
        return message_response(json.dumps(_answer(evidence_id, "hotel limit")))

    mock = MockAnthropic(handler)
    _install(monkeypatch, mock)
    with TestClient(app) as client:
        def login(name: str) -> dict[str, str]:
            token = client.post("/auth/login", json={"username": name, "password": password}).json()["access_token"]
            return {"Authorization": f"Bearer {token}"}

        fin1, ops1 = login("fin1"), login("ops1")
        finance_doc = _upload(
            client, "finance_only.txt", "Finance only: hotel limit exception for the CFO is INR 91,000.", fin1
        )
        _upload(client, "org_policy.txt", POLICY, ops1, access_level="organization")

        response = client.post("/qa", headers=ops1, json={"question": "What is the hotel limit?"})
        assert response.status_code == 200, response.text
        forbidden = client.post(
            "/qa",
            headers=ops1,
            json={"question": "hotel limit exception", "document_ids": [finance_doc]},
        )
        assert forbidden.status_code == 404

    sent = json.dumps([request.content.decode("utf-8") for request in mock.requests])
    assert "INR 6,500" in sent
    assert "91,000" not in sent and "finance_only.txt" not in sent
    assert len(mock.requests) == 1  # the rejected request never reached the provider


# ------------------------------------------------------------------------------ status


def test_system_status_reports_anthropic_accurately_and_never_returns_the_key(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_api_key", SecretStr(KEY))
    monkeypatch.setattr(settings, "llm_model", "claude-mock-model")
    with TestClient(app) as client:
        configured = client.get("/system/status")
        assert configured.status_code == 200
        llm = configured.json()["llm"]
        assert llm == {
            "configured": True,
            "provider": "anthropic",
            "model": "claude-mock-model",
            "endpoint_scope": "remote",
            "error": None,
        }

        monkeypatch.setattr(settings, "llm_api_key", None)
        missing_key = client.get("/system/status").json()["llm"]
        assert missing_key["configured"] is False and "EVIDENCEDESK_LLM_API_KEY" in missing_key["error"]

        monkeypatch.setattr(settings, "llm_api_key", SecretStr(KEY))
        monkeypatch.setattr(settings, "llm_model", None)
        missing_model = client.get("/system/status").json()["llm"]
        assert missing_model["configured"] is False and "LLM_MODEL" in missing_model["error"]

    assert KEY not in configured.text


class _FixedEmbedder:
    identity = EmbeddingModelIdentity(provider="test_stub", model_name="fixed", model_version="1", dimensions=4)

    def embed_texts(self, texts):  # noqa: ANN001, ANN201
        return [list(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32).tolist()) for _ in texts]


def test_retrieval_mode_is_hybrid_only_when_vectors_are_actually_stored(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api import documents as documents_api

    monkeypatch.setattr(settings, "embedding_provider", "onnx_local")
    monkeypatch.setattr(system_api, "build_embedding_provider", lambda _s: _FixedEmbedder())
    monkeypatch.setattr(documents_api, "build_embedding_provider", lambda _s: _FixedEmbedder())
    with TestClient(app) as client:
        doc_id = _upload(client, "policy.txt", POLICY)

        before = client.get("/system/status").json()
        assert before["embeddings"]["configured"] is True
        assert before["retrieval_mode"] == "lexical_only"
        assert before["embedding_coverage"]["embedded_documents"] == 0
        assert before["embedding_coverage"]["searchable_documents"] == 1

        assert client.post(f"/documents/{doc_id}/embed").status_code == 200
        after = client.get("/system/status").json()
        assert after["retrieval_mode"] == "hybrid"
        assert after["embedding_coverage"]["embedded_documents"] == 1
        assert after["embedding_coverage"]["chunks_embedded"] == after["embedding_coverage"]["chunks_total"] > 0

    monkeypatch.setattr(settings, "embedding_provider", "none")
    with TestClient(app) as client:
        off = client.get("/system/status").json()
    assert off["retrieval_mode"] == "lexical_only" and off["embedding_coverage"] is None


def test_model_listing_is_admin_only_metadata_and_flags_the_configured_model(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock = MockAnthropic(
        lambda _r: httpx.Response(
            200,
            json={
                "data": [
                    {"id": "claude-mock-model", "display_name": "Mock", "capabilities": {"structured_outputs": {"supported": True}}},
                    {"id": "claude-other"},
                ],
                "has_more": False,
            },
        )
    )
    provider = AnthropicLLMProvider(api_key=SecretStr(KEY), model_name=None, transport=mock.transport)
    monkeypatch.setattr(system_api, "build_anthropic_provider", lambda *_a, **_k: provider)
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    monkeypatch.setattr(settings, "llm_model", "claude-mock-model")

    with TestClient(app) as client:
        listing = client.get("/system/llm/models")
        assert listing.status_code == 200, listing.text
        data = listing.json()
        assert data["configured_model_available"] is True
        assert [(m["id"], m["selected"]) for m in data["models"]] == [("claude-mock-model", True), ("claude-other", False)]
        assert KEY not in listing.text

        monkeypatch.setattr(settings, "llm_model", "claude-retired")
        assert client.get("/system/llm/models").json()["configured_model_available"] is False

        app.dependency_overrides[get_current_principal] = lambda: Principal(
            user_id="u1", username="analyst", role="analyst", department="Finance"
        )
        assert client.get("/system/llm/models").status_code == 403

        app.dependency_overrides[get_current_principal] = lambda: Principal(user_id=None, username="a", role="admin")
        monkeypatch.setattr(settings, "llm_provider", "openai_compatible")
        assert client.get("/system/llm/models").status_code == 400

    assert all(request.method == "GET" for request in mock.requests)


def test_no_provider_secret_is_ever_part_of_a_public_response_model() -> None:
    from app.schemas import qa as qa_schemas
    from app.schemas import system as system_schemas

    names = {
        field.lower()
        for model in (
            system_schemas.SystemStatusResponse,
            system_schemas.ProviderStatus,
            system_schemas.LLMModelListResponse,
            qa_schemas.QuestionAnswerResponse,
        )
        for field in model.model_fields
    }
    assert not {name for name in names if "key" in name or "secret" in name or "password" in name}
