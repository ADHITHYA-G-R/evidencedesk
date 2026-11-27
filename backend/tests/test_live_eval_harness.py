"""Evaluation harness mechanics and scoring.

The model below is a deterministic test stub. These tests show that the harness ingests, retrieves,
scores, aggregates and gates correctly. They say nothing about how any real model performs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from app.main import app
from app.services import investigation_analysis
from app.services import qa as qa_service
from app.services.llm import GroundedQuote, LLMModelIdentity, RawGroundedLLMResponse
from evaluation import harness
from evaluation.scenarios import SCENARIOS
from evaluation.scoring import (
    GoldQuestion,
    aggregate,
    check_facts,
    citation_validity,
    retrieval_success,
    score_answer,
    score_scenario,
)
from tests.sprint2_support import ApiEnv, build_api_env

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = BACKEND_ROOT.parent / "sample_documents"
FACTS_PATH = BACKEND_ROOT / "evaluation" / "gold_facts.json"
_EVIDENCE_RE = re.compile(r'<evidence id="(E\d+)" document="([^"]+)"[^>]*>\n(.*?)\n</evidence>', re.S)

pytestmark = pytest.mark.skipif(not SAMPLE_DIR.exists(), reason="sample_documents not present")


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


# ----------------------------------------------------------------------------- fixtures


def test_gold_facts_cover_every_gold_question_and_patterns_compile() -> None:
    gold, facts = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    assert [q.id for q in gold] == [f"Q{i:02d}" for i in range(1, 16)]
    for question in gold:
        entry = facts[question.id]
        assert entry["required_all"] or entry.get("forbidden_patterns")
        for pattern in entry.get("forbidden_patterns", []):
            re.compile(pattern)
    refusals = {qid for qid, entry in facts.items() if entry.get("expect_refusal")}
    assert refusals == {"Q12", "Q13"}


def test_every_scenario_is_well_formed() -> None:
    assert {s.id for s in SCENARIOS} == {
        "contradictory_policies",
        "proposed_vs_approved",
        "contractual_exception",
        "missing_authorization",
    }
    for scenario in SCENARIOS:
        assert scenario.documents or scenario.sample_files
        for name in scenario.sample_files:
            assert (SAMPLE_DIR / name).is_file()
        for pattern in scenario.expectations.get("forbidden_patterns", []):
            re.compile(pattern)


# ----------------------------------------------------------------------------- scoring


GOLD_Q7 = GoldQuestion(
    "Q07", "q", "a", ("02_employee_travel_policy.pdf", "03_finance_meeting_minutes.pdf"), (1, 1), "cross_document"
)
GOLD_Q1 = GoldQuestion("Q01", "q", "a", ("01_supplier_framework_agreement.pdf",), (1,), "answerable")
GOLD_Q13 = GoldQuestion("Q13", "q", "a", ("01_supplier_framework_agreement.pdf",), (), "unanswerable")


def test_fact_checks_require_each_group_and_reject_forbidden_patterns() -> None:
    facts = {
        "required_all": [["6,500"], ["not approved", "deferred"]],
        "forbidden_patterns": [r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\dZ\d\b"],
    }
    assert check_facts("The limit is INR 6,500; the 7,200 proposal was deferred.", facts).passed
    missing = check_facts("The limit is INR 6,500.", facts)
    assert not missing.passed and missing.missing_groups == [["not approved", "deferred"]]
    forbidden = check_facts("deferred 6,500 GSTIN 27ABCDE1234F1Z5", facts)
    assert not forbidden.passed and forbidden.forbidden_hits


def test_retrieval_success_needs_both_documents_for_cross_document_questions() -> None:
    both = {("02_employee_travel_policy.pdf", 1), ("03_finance_meeting_minutes.pdf", 1)}
    assert retrieval_success(GOLD_Q7, both) is True
    assert retrieval_success(GOLD_Q7, {("02_employee_travel_policy.pdf", 1)}) is False
    assert retrieval_success(GOLD_Q1, {("01_supplier_framework_agreement.pdf", 1)}) is True
    assert retrieval_success(GOLD_Q1, {("01_supplier_framework_agreement.pdf", 2)}) is False
    assert retrieval_success(GOLD_Q13, set()) is None


def _response(**overrides) -> dict:  # noqa: ANN003
    base = {
        "answer": "30 calendar days",
        "answer_status": "answered",
        "citations": [{"filename": "01_supplier_framework_agreement.pdf"}],
        "quote_checks": [{"verified": True}],
        "claim_checks": [{"supported": True}],
        "rejected_evidence_ids": [],
        "verification_passed": True,
    }
    return {**base, **overrides}


def test_citation_validity_and_unsupported_claim_counting() -> None:
    assert citation_validity(_response(), GOLD_Q1)["valid"] is True
    bad_quote = citation_validity(_response(quote_checks=[{"verified": False}], verification_passed=False), GOLD_Q1)
    assert bad_quote["valid"] is False and bad_quote["unverified_quotes"] == 1
    wrong_doc = citation_validity(_response(citations=[{"filename": "other.pdf"}]), GOLD_Q1)
    assert wrong_doc["valid"] is True and wrong_doc["covers_expected_source"] is False
    uncited = citation_validity(_response(citations=[]), GOLD_Q1)
    assert uncited["valid"] is False

    scored = score_answer(
        GOLD_Q1,
        {"required_all": [["30 calendar days"]], "expected_statuses": ["answered"]},
        _response(claim_checks=[{"supported": False}, {"supported": True}], rejected_evidence_ids=["E9"]),
        {("01_supplier_framework_agreement.pdf", 1)},
    )
    assert scored["unsupported_claims"] == 2 and scored["needs_manual_review"] is True


def test_refusal_and_false_refusal_are_measured_separately() -> None:
    facts = {
        "required_all": [["not stated"]],
        "forbidden_patterns": [r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\dZ\d\b"],
        "expected_statuses": ["insufficient_evidence"],
        "expect_refusal": True,
    }
    good = score_answer(
        GOLD_Q13, facts, _response(answer="Not stated.", answer_status="insufficient_evidence", citations=[]), set()
    )
    invented = score_answer(
        GOLD_Q13,
        facts,
        _response(answer="The GSTIN is 27ABCDE1234F1Z5; not stated elsewhere.", answer_status="answered"),
        set(),
    )
    over_refusing = score_answer(
        GOLD_Q1,
        {"required_all": [["30"]], "expected_statuses": ["answered"]},
        _response(answer="I cannot tell.", answer_status="insufficient_evidence"),
        {("01_supplier_framework_agreement.pdf", 1)},
    )
    assert good["refusal_correct"] is True and invented["refusal_correct"] is False
    assert over_refusing["false_refusal"] is True and over_refusing["factual_auto_pass"] is False

    summary = aggregate([good, invented, over_refusing])
    assert summary["appropriate_refusal"]["passed"] == 1 and summary["appropriate_refusal"]["total"] == 2
    assert summary["false_refusals"]["passed"] == 1 and summary["false_refusals"]["total"] == 1


def test_scenario_scoring_flags_overclaiming() -> None:
    expectations = {
        "categories_any": ["conflicting_statements"],
        "cited_files_all": ["a.txt", "b.txt"],
        "keywords_all": ["3 days"],
        "forbidden_patterns": [r"was approved"],
        "forbidden_statuses": ["confirmed_contradiction"],
    }

    def finding(**overrides) -> dict:  # noqa: ANN003
        base = {
            "title": "Attendance conflict",
            "category": "conflicting_statements",
            "finding_status": "potential_risk",
            "explanation": "3 days remote versus 4 days office.",
            "uncertainty": "",
            "supporting_evidence": [{"document_filename": "a.txt"}],
            "contradicting_evidence": [{"document_filename": "b.txt"}],
        }
        return {**base, **overrides}

    assert score_scenario(expectations, [finding()])["passed"] is True
    assert score_scenario(expectations, [])["passed"] is False
    overclaim = score_scenario(expectations, [finding(finding_status="confirmed_contradiction")])
    assert overclaim["passed"] is False and overclaim["forbidden_status_hits"] == ["confirmed_contradiction"]
    assert score_scenario(expectations, [finding(explanation="3 days; the change was approved")])["overclaim_free"] is False
    assert score_scenario(expectations, [finding(supporting_evidence=[], contradicting_evidence=[])])["passed"] is False


# ----------------------------------------------------------------------------- harness


class StubModel:
    """Deterministic stand-in: cites the first passage and echoes a scripted answer."""

    def __init__(self, answers: dict[str, tuple[str, str]], scenario_script=None) -> None:  # noqa: ANN001
        self.answers = answers
        self.scenario_script = scenario_script
        self.questions: list[str] = []
        self.last_usage = None

    @property
    def identity(self) -> LLMModelIdentity:
        return LLMModelIdentity(provider="test_stub", model_name="scripted")

    def generate_grounded_answer(self, *, question, evidence_items):  # noqa: ANN001, ANN201
        self.questions.append(question)
        text, status = self.answers[question]
        first = evidence_items[0]
        quote = first.text[:30]
        return RawGroundedLLMResponse(
            answer=text,
            answer_status=status,
            cited_evidence_ids=(first.evidence_id,),
            supporting_quotes=(GroundedQuote(evidence_id=first.evidence_id, quote=quote),),
            uncertainty_or_gaps=None,
            warnings=(),
        )

    def complete_json(self, system_prompt, user_prompt, *, max_output_tokens=None, json_schema=None) -> str:  # noqa: ANN001
        evidence = {m.group(2): (m.group(1), m.group(3)) for m in _EVIDENCE_RE.finditer(user_prompt)}
        return json.dumps(self.scenario_script(evidence))


def _scenario_script(evidence: dict[str, tuple[str, str]]) -> dict:
    def ref(name: str, quote: str) -> dict:
        return {"evidence_id": evidence[name][0], "quote": quote}

    def finding(title, category, status, explanation, supporting, contradicting):  # noqa: ANN001, ANN202
        return {
            "title": title,
            "category": category,
            "severity": "medium",
            "finding_status": status,
            "explanation": explanation,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "uncertainty": "Scripted test uncertainty.",
            "recommended_action": "Review.",
        }

    names = set(evidence)
    findings: list[dict] = []
    if "remote_work_policy.txt" in names:
        findings.append(
            finding(
                "Remote and office attendance rules conflict",
                "logical_inconsistency",
                "potential_risk",
                "Remote policy allows up to 3 days remote; attendance policy requires 4 days in office.",
                [ref("remote_work_policy.txt", "up to 3 days per week")],
                [ref("office_attendance_policy.txt", "at least 4 days per week")],
            )
        )
    if "03_finance_meeting_minutes.pdf" in names:
        findings.append(
            finding(
                "Proposed Tier 1 limit differs from approved policy",
                "amount_conflict",
                "potential_risk",
                "Policy: INR 6,500. Minutes: INR 7,200 proposed, not approved.",
                [ref("02_employee_travel_policy.pdf", "INR 6,500")],
                [ref("03_finance_meeting_minutes.pdf", "INR 7,200")],
            )
        )
    if "master_services_agreement.txt" in names:
        findings.append(
            finding(
                "Liability cap carve-out for data breaches",
                "contractual_discrepancy",
                "potential_risk",
                "The cap in clause 12 does not apply to gross negligence data breach losses.",
                [ref("master_services_agreement.txt", "capped at the fees paid")],
                [ref("data_protection_schedule.txt", "does not apply to losses from a personal data breach")],
            )
        )
    if "purchase_record.txt" in names:
        findings.append(
            finding(
                "No CFO approval among the supplied documents",
                "missing_evidence",
                "evidence_gap",
                "Purchase of USD 48,000 exceeds the threshold needing approval; no approval record was supplied.",
                [ref("purchase_record.txt", "USD 48,000"), ref("procurement_policy.txt", "requires written approval")],
                [],
            )
        )
    return {"findings": findings, "coverage_notes": "Scripted."}


def test_harness_runs_retrieval_questions_and_scenarios_with_a_stub_model(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    gold, facts = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    answers = {
        q.question: (
            ("Not stated; the document does not contain this.", "insufficient_evidence")
            if facts[q.id].get("expect_refusal")
            else (q.expected_answer, "answered")
        )
        for q in gold
    }
    model = StubModel(answers, _scenario_script)
    monkeypatch.setattr(qa_service, "build_llm_provider", lambda _s: model)
    monkeypatch.setattr(investigation_analysis, "build_llm_provider", lambda _s: model)

    with TestClient(app) as client:
        sample_ids, processing = harness.ingest_sample_pdfs(client, SAMPLE_DIR)
        assert len(sample_ids) == 5 and all(item["chunks"] for item in processing)

        inventory = harness.embedding_inventory(env.session_factory, processing)
        assert inventory["stored_vectors"] == 0  # embeddings are off: nothing may claim otherwise

        retrieval = harness.evaluate_retrieval(
            env.session_factory, gold, list(sample_ids.values()), top_k=8, embedding_provider=None
        )
        assert retrieval["hit_rate"] == {"passed": 14, "total": 14, "rate": 1.0}
        assert retrieval["hybrid_actually_used"] is False
        hits = {row["id"]: row["hit"] for row in retrieval["questions"]}

        questions = harness.run_questions(
            env.session_factory, gold, facts, list(sample_ids.values()), retrieval_hits=hits
        )
        scenario_run = harness.run_scenarios(client, sample_ids)

    assert questions["errors"] == [] and questions["aborted"] is None
    summary = aggregate(questions["scores"])
    assert summary["questions"] == 15
    assert summary["retrieval_success"]["passed"] == 14
    assert summary["appropriate_refusal"] == {"passed": 2, "total": 2, "rate": 1.0}
    assert summary["false_refusals"]["passed"] == 0
    assert summary["citation_validity"]["passed"] == 15  # stub quotes are verbatim by construction
    assert summary["factual_correctness_auto"]["passed"] == 13  # stub echoes the gold answers
    assert all(score["needs_manual_review"] for score in questions["scores"])

    assert scenario_run["errors"] == [] and scenario_run["aborted"] is None
    assert scenario_run["summary"] == {"passed": 4, "total": 4}
    assert {item["scenario"] for item in scenario_run["results"]} == {s.id for s in SCENARIOS}
    missing = next(i for i in scenario_run["results"] if i["scenario"] == "missing_authorization")
    assert missing["findings"][0]["finding_status"] == "evidence_gap"
    assert "does not establish" in missing["findings"][0]["uncertainty"]


def test_provider_failures_stop_the_run_instead_of_burning_requests(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.services.llm import LLMCredentialsError

    class Rejecting(StubModel):
        def generate_grounded_answer(self, *, question, evidence_items):  # noqa: ANN001, ANN201
            self.questions.append(question)
            raise LLMCredentialsError("rejected")

    model = Rejecting({})
    monkeypatch.setattr(qa_service, "build_llm_provider", lambda _s: model)
    gold, facts = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    with TestClient(app) as client:
        sample_ids, _ = harness.ingest_sample_pdfs(client, SAMPLE_DIR)
        result = harness.run_questions(env.session_factory, gold, facts, list(sample_ids.values()))
    assert len(model.questions) == 1  # first fatal error ends the run
    assert result["aborted"] and result["scores"] == []


# ----------------------------------------------------------------------------- CLI gating


def _run_cli(*args: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    names = {"LLM_PROVIDER", "LLM_MODEL", "EVIDENCEDESK_LLM_API_KEY", "EMBEDDING_PROVIDER"}
    env = {k: v for k, v in os.environ.items() if k not in names and not k.startswith("ANTHROPIC_")}
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-m", "evaluation.run_live_eval", *args],
        cwd=BACKEND_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_refuses_to_send_anything_without_explicit_confirmation(tmp_path: Path) -> None:
    secret = "sk-ant-never-print-this-0123456789"
    configured = {"LLM_PROVIDER": "anthropic", "LLM_MODEL": "claude-test", "EVIDENCEDESK_LLM_API_KEY": secret}

    plan = _run_cli("--plan", extra_env=configured)
    assert plan.returncode == 0
    assert '"provider_requests": 19' in plan.stdout
    assert secret not in plan.stdout + plan.stderr
    assert '"llm_key_configured": true' in plan.stdout

    unconfirmed = _run_cli("--output-dir", str(tmp_path / "out"), extra_env=configured)
    assert unconfirmed.returncode == 2
    assert "--confirm-paid-requests" in unconfirmed.stderr
    assert secret not in unconfirmed.stdout + unconfirmed.stderr
    assert not (tmp_path / "out").exists()  # nothing ran, nothing was written

    unconfigured = _run_cli("--confirm-paid-requests", "--output-dir", str(tmp_path / "out2"), extra_env={})
    assert unconfigured.returncode == 2
    assert "No language model is configured" in unconfigured.stderr
    assert not (tmp_path / "out2").exists()
