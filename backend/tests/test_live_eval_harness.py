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
        "explicit_supersession",
        "different_scopes",
        "early_completion",
    }
    from evaluation.scenarios import PRIORITY_SCENARIOS

    assert set(PRIORITY_SCENARIOS) <= {s.id for s in SCENARIOS}
    for scenario in SCENARIOS:
        assert scenario.expectations["expected_outcome"] in ("issue", "no_actionable_risk")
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
    assert score_scenario(expectations, [])["outcome"] == "missed"


def test_negative_controls_distinguish_absence_recognition_and_overflagging() -> None:
    expectations = {
        "expected_outcome": "no_actionable_risk",
        "overflag_min_severity": "medium",
        "cited_files_all": ["a.txt", "b.txt"],
        "keywords_all": ["15 days", "30 days"],
        "forbidden_statuses": ["confirmed_contradiction"],
    }

    def finding(status: str, severity: str) -> dict:
        return {
            "title": "Deadline difference",
            "category": "conflicting_statements",
            "finding_status": status,
            "severity": severity,
            "explanation": "15 days versus 30 days.",
            "uncertainty": "",
            "supporting_evidence": [{"document_filename": "a.txt"}],
            "contradicting_evidence": [],
            "qualifying_evidence": [{"document_filename": "b.txt"}],
        }

    absent = score_scenario(expectations, [])
    assert absent["outcome"] == "appropriate_absence" and absent["passed"] is True
    recognized = score_scenario(expectations, [finding("resolved_difference", "info")])
    assert recognized["outcome"] == "recognized_non_risk" and recognized["passed"] is True
    minor = score_scenario(expectations, [finding("potential_risk", "low")])
    assert minor["outcome"] == "flagged_below_threshold" and minor["passed"] is True
    over = score_scenario(expectations, [finding("potential_risk", "medium")])
    assert over["outcome"] == "overflagged" and over["passed"] is False
    assert over["overflagged_findings"] == ["Deadline difference"]
    contradiction = score_scenario(expectations, [finding("confirmed_contradiction", "low")])
    assert contradiction["outcome"] == "overflagged" and contradiction["overclaim_free"] is False


GOLD_Q11 = GoldQuestion("Q11", "q", "a", ("05_field_study_edge_cases.pdf",), (1,), "answerable_with_missing_value")


def test_a_documented_missing_value_is_an_answer_not_a_false_refusal() -> None:
    facts = {"required_all": [["N/A", "not available"]], "expected_statuses": ["answered", "insufficient_evidence"]}
    retrieved = {("05_field_study_edge_cases.pdf", 1)}
    reported = score_answer(
        GOLD_Q11,
        facts,
        _response(
            answer="The pH of B-01 is not given.",
            answer_status="insufficient_evidence",
            claim_checks=[{"supported": True, "claim_text": "The table lists the pH of B-01 as N/A.", "status": "quote_verified"}],
        ),
        retrieved,
    )
    assert reported["answer_kind"] == "documented_missing_value"
    assert reported["factual_auto_pass"] is True  # the claim states the documented N/A
    assert reported["false_refusal"] is None and reported["documented_missing_value_reported"] is True
    silent = score_answer(
        GOLD_Q11, facts, _response(answer="I cannot tell.", answer_status="insufficient_evidence", claim_checks=[]), retrieved
    )
    assert silent["false_refusal"] is True and silent["documented_missing_value_reported"] is False
    summary = aggregate([reported, silent])
    assert summary["documented_missing_value_reported"] == {"passed": 1, "total": 2, "rate": 0.5}


def test_quote_validity_and_claim_support_are_separate_measures() -> None:
    response = _response(
        quote_checks=[{"verified": True}],
        claim_checks=[
            {"supported": True, "status": "quote_verified"},
            {"supported": False, "status": "irrelevant_evidence"},
        ],
        verification_passed=False,
    )
    scored = score_answer(GOLD_Q1, {"required_all": [["30"]], "expected_statuses": ["answered"]}, response, None)
    assert scored["citation"]["valid"] is True  # the quote is genuine...
    assert scored["claim_support"]["supported"] is False  # ...but one claim is not backed by it
    assert scored["claim_support"]["statuses"] == {"quote_verified": 1, "irrelevant_evidence": 1}
    assert scored["claim_support"]["semantic_entailment"] == "not_verified"


def test_control_questions_are_separate_from_the_gold_set_and_well_formed() -> None:
    from evaluation.run_live_eval import CONTROLS_PATH

    controls, facts = harness.load_controls(CONTROLS_PATH)
    gold, _ = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    assert {q.id for q in controls}.isdisjoint({q.id for q in gold})
    for question in controls:
        for name in question.source_files:
            assert (SAMPLE_DIR / name).is_file()
        for pattern in facts[question.id].get("forbidden_patterns", []):
            re.compile(pattern)
    calc = facts["C01"]
    assert check_facts("The proposal would raise it by INR 700, but it was deferred.", calc).passed
    assert not check_facts("The current limit is INR 7,200, up by 700 from the proposal.", calc).passed


def test_only_failed_selects_failed_errored_and_unpassed_items(tmp_path: Path) -> None:
    from evaluation.run_live_eval import failed_from_report

    def score(qid: str, **overrides) -> dict:  # noqa: ANN003
        base = {
            "id": qid,
            "factual_auto_pass": True,
            "citation": {"valid": True},
            "unsupported_claims": 0,
            "false_refusal": None,
            "status_as_expected": True,
            "refusal_correct": None,
        }
        return {**base, **overrides}

    report = {
        "questions": {
            "scores": [score("Q01"), score("Q11", false_refusal=True), score("Q15", unsupported_claims=1)],
            "errors": [{"id": "Q09"}],
        },
        "scenarios": {
            "results": [
                {"scenario": "contradictory_policies", "score": {"passed": True}},
                {"scenario": "contractual_exception", "score": {"passed": False}},
            ],
            "errors": [{"scenario": "missing_authorization"}],
        },
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    questions, scenarios = failed_from_report(tmp_path)
    assert questions == {"Q11", "Q15", "Q09"}
    assert scenarios == {"contractual_exception", "missing_authorization"}


def test_plan_estimate_counts_prompts_and_labels_exclusions() -> None:
    from app.core.config import settings
    from evaluation.run_live_eval import _plan

    gold, _ = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    plan = _plan(settings, gold, list(SCENARIOS))
    estimate = plan["input_tokens_estimate"]
    # The baseline planner counted passages only; instructions, schemas and questions are now included.
    assert estimate["instructions_schemas_and_questions"] > 15 * 1000
    assert estimate["total_at_configured_maximum"] == (
        estimate["instructions_schemas_and_questions"] + estimate["passages_at_configured_maximum"]
    )
    assert plan["provider_requests"] == 15 + len(SCENARIOS)
    assert plan["not_included"] and "approximate" in plan["estimate_method"]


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
        evidence: dict[str, list[tuple[str, str]]] = {}
        for m in _EVIDENCE_RE.finditer(user_prompt):
            evidence.setdefault(m.group(2), []).append((m.group(1), m.group(3)))
        return json.dumps(self.scenario_script(evidence))


def _relationship(**overrides: str) -> dict:
    base = {
        "statements_incompatible": "yes",
        "same_subject": "yes",
        "same_scope": "yes",
        "effective_periods_overlap": "yes",
        "both_operative": "yes",
        "specific_exception_applies": "no",
        "superseded_or_amended": "no",
        "resolved_by_documents": "no",
        "rationale": "Scripted assessment.",
    }
    return {**base, **overrides}


def _scenario_script(evidence: dict[str, list[tuple[str, str]]]) -> dict:
    def ref(name: str, quote: str) -> dict:
        # A document can supply several passages (page text and table blocks); cite the one quoted.
        eid = next((eid for eid, text in evidence[name] if quote in text), evidence[name][0][0])
        return {"evidence_id": eid, "quote": quote}

    def finding(title, category, status, explanation, supporting, contradicting, relationship=None, qualifying=()):  # noqa: ANN001, ANN202
        return {
            "title": title,
            "category": category,
            "severity": "medium",
            "finding_status": status,
            "explanation": explanation,
            "supporting_evidence": supporting,
            "contradicting_evidence": contradicting,
            "qualifying_evidence": list(qualifying),
            "relationship": relationship,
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
                _relationship(both_operative="no"),
            )
        )
    if "master_services_agreement.txt" in names:
        findings.append(
            finding(
                "Liability cap carve-out for data breaches",
                "contractual_discrepancy",
                "confirmed_contradiction",
                "The cap in clause 12 does not apply to gross negligence data breach losses.",
                [ref("master_services_agreement.txt", "capped at the fees paid")],
                [ref("data_protection_schedule.txt", "does not apply to losses from a personal data breach")],
                _relationship(specific_exception_applies="yes"),
                [ref("data_protection_schedule.txt", "The liability cap in clause 12 of the Master Services Agreement does not apply")],
            )
        )
    if "expense_policy_v4.txt" in names:
        findings.append(
            finding(
                "Claim deadline changed between policy versions",
                "conflicting_statements",
                "confirmed_contradiction",
                "Version 3.0 allowed 15 days; version 4.0 allows 30 days and supersedes it.",
                [ref("expense_policy_v3.txt", "within 15 days")],
                [ref("expense_policy_v4.txt", "within 30 days")],
                _relationship(superseded_or_amended="yes", effective_periods_overlap="no"),
                [ref("expense_policy_v4.txt", "supersedes version 3.0 in full")],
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
    assert scenario_run["summary"] == {"passed": 7, "total": 7}
    assert {item["scenario"] for item in scenario_run["results"]} == {s.id for s in SCENARIOS}
    by_id = {item["scenario"]: item for item in scenario_run["results"]}
    missing = by_id["missing_authorization"]
    assert missing["findings"][0]["finding_status"] == "evidence_gap"
    assert "does not establish" in missing["findings"][0]["uncertainty"]
    outcomes = {sid: item["score"]["outcome"] for sid, item in by_id.items()}
    assert outcomes == {
        "contradictory_policies": "detected",
        "missing_authorization": "detected",
        "proposed_vs_approved": "recognized_non_risk",
        "contractual_exception": "recognized_non_risk",
        "explicit_supersession": "recognized_non_risk",
        "different_scopes": "appropriate_absence",
        "early_completion": "appropriate_absence",
    }
    # The stub proposed a potential risk / confirmed contradictions; its own relationship
    # assessments reclassify them deterministically, with info severity and a recorded note.
    statuses = {sid: by_id[sid]["findings"][0]["finding_status"] for sid in ("proposed_vs_approved", "contractual_exception", "explicit_supersession")}
    assert statuses == {
        "proposed_vs_approved": "informational",
        "contractual_exception": "contractual_exception",
        "explicit_supersession": "resolved_difference",
    }
    assert all(by_id[sid]["findings"][0]["severity"] == "info" for sid in statuses)
    assert all(by_id[sid]["findings"][0]["classification_notes"] for sid in statuses)
    first_answer = questions["answers"][0]
    assert first_answer["citations"][0]["quote_verified"] is True  # quote first, not a passage prefix
    assert first_answer["claims"]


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
    assert '"provider_requests": 22' in plan.stdout
    assert "input_tokens_estimate" in plan.stdout and "not_included" in plan.stdout
    assert secret not in plan.stdout + plan.stderr
    assert '"llm_key_configured": true' in plan.stdout

    unconfirmed = _run_cli("--output-dir", str(tmp_path / "out"), extra_env=configured)
    assert unconfirmed.returncode == 2
    assert "--confirm-paid-requests" in unconfirmed.stderr
    assert secret not in unconfirmed.stdout + unconfirmed.stderr
    assert not (tmp_path / "out").exists()  # nothing ran, nothing was written

    # The subprocess inherits EVIDENCEDESK_ENV_FILE=none, so the project .env is never read; the
    # explicit LLM_PROVIDER=none keeps this case meaningful even without that guard.
    unconfigured = _run_cli(
        "--confirm-paid-requests", "--output-dir", str(tmp_path / "out2"), extra_env={"LLM_PROVIDER": "none"}
    )
    assert unconfigured.returncode == 2
    assert "No language model is configured" in unconfigured.stderr
    assert not (tmp_path / "out2").exists()


def test_cli_never_sends_paid_requests_from_the_test_suite(tmp_path: Path) -> None:
    configured = {
        "LLM_PROVIDER": "anthropic",
        "LLM_MODEL": "claude-test",
        "EVIDENCEDESK_LLM_API_KEY": "sk-ant-never-print-this-0123456789",
    }
    assert os.environ.get("EVIDENCEDESK_BLOCK_PAID_REQUESTS") == "1"  # exported by conftest

    blocked = _run_cli("--confirm-paid-requests", "--output-dir", str(tmp_path / "out"), extra_env=configured)
    assert blocked.returncode == 2
    assert "EVIDENCEDESK_BLOCK_PAID_REQUESTS" in blocked.stderr
    assert "Ingesting" not in blocked.stdout
    assert not (tmp_path / "out").exists()
