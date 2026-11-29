"""Pure scoring helpers for the live evaluation. They never contact a model.

Every automatic verdict here is a heuristic. Key-fact matching cannot prove that an answer is
correct or that a citation entails it, so reports always carry a manual-review marker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class GoldQuestion:
    id: str
    question: str
    expected_answer: str
    source_files: tuple[str, ...]
    source_pages: tuple[int, ...]
    answerability: str


@dataclass(slots=True)
class FactCheck:
    passed: bool
    missing_groups: list[list[str]] = field(default_factory=list)
    forbidden_hits: list[str] = field(default_factory=list)


def parse_gold(items: list[dict[str, Any]]) -> list[GoldQuestion]:
    return [
        GoldQuestion(
            id=item["id"],
            question=item["question"],
            expected_answer=item["expected_answer"],
            source_files=tuple(part.strip() for part in item["source_file"].split(";") if part.strip()),
            source_pages=tuple(int(page) for page in item["source_pages"]),
            answerability=item["answerability"],
        )
        for item in items
    ]


def check_facts(answer: str, facts: dict[str, Any]) -> FactCheck:
    """Each required group needs one of its phrases; no forbidden pattern may match."""
    lowered = answer.lower()
    missing = [
        list(group)
        for group in facts.get("required_all", [])
        if not any(phrase.lower() in lowered for phrase in group)
    ]
    hits = [
        pattern for pattern in facts.get("forbidden_patterns", []) if re.search(pattern, answer)
    ]
    return FactCheck(passed=not missing and not hits, missing_groups=missing, forbidden_hits=hits)


def retrieval_success(
    question: GoldQuestion, retrieved: set[tuple[str, int | None]]
) -> bool | None:
    """Did retrieval surface the expected source page(s)? ``None`` when no source page exists."""
    if not question.source_pages:
        return None
    if question.answerability == "cross_document":
        return all(
            (name, page) in retrieved
            for name, page in zip(question.source_files, question.source_pages, strict=True)
        )
    name = question.source_files[0]
    return any((name, page) in retrieved for page in question.source_pages)


ANSWER_KINDS = {
    "answerable": "answerable",
    "cross_document": "answerable",
    # The document answers by recording the value as unavailable (for example "N/A").
    "answerable_with_missing_value": "documented_missing_value",
    "insufficient_evidence": "insufficient_evidence",
    "unanswerable": "unanswerable",
}


def answer_kind(question: GoldQuestion) -> str:
    return ANSWER_KINDS.get(question.answerability, "answerable")


def citation_validity(response: dict[str, Any], question: GoldQuestion) -> dict[str, Any]:
    """Machine-checkable citation properties of one /qa response.

    ``valid`` (quote validity) means every cited ID was supplied, every quote was found verbatim
    in its passage, and an answered question cites at least one passage. It says nothing about
    whether the quotes support the claims; that is ``claim_support``. ``covers_expected_source``
    checks that the expected document was cited. None of these proves semantic correctness.
    """
    quote_checks = response.get("quote_checks", [])
    rejected = response.get("rejected_evidence_ids", [])
    cited_files = {citation["filename"] for citation in response.get("citations", [])}
    needs_citation = response.get("answer_status") in (
        "answered",
        "partially_answered",
        "conflicting_evidence",
    )
    valid = (
        not rejected
        and all(check.get("verified") for check in quote_checks)
        and (bool(cited_files) or not needs_citation)
    )
    covers = (
        None
        if not question.source_files or not question.source_pages
        else all(name in cited_files for name in question.source_files)
    )
    return {
        "valid": valid,
        "covers_expected_source": covers,
        "rejected_evidence_ids": list(rejected),
        "unverified_quotes": sum(1 for check in quote_checks if not check.get("verified")),
        "cited_files": sorted(cited_files),
    }


def claim_support(response: dict[str, Any]) -> dict[str, Any]:
    """Claim-level outcome, reported apart from quote validity.

    ``supported`` means every claim passed its deterministic checks (quote-verified, verified
    calculation, labelled inference or gap statement). It is not semantic entailment.
    """
    checks = response.get("claim_checks", [])
    statuses: dict[str, int] = {}
    for check in checks:
        status = check.get("status") or ("heuristic_overlap" if check.get("supported") else "unsupported")
        statuses[status] = statuses.get(status, 0) + 1
    unsupported = [check for check in checks if not check.get("supported")]
    summary = response.get("verification_summary") or {}
    return {
        "supported": not unsupported,
        "claims": len(checks),
        "unsupported": len(unsupported),
        "statuses": statuses,
        "method": summary.get("method", "sentence_heuristic" if checks else "none"),
        "semantic_entailment": "not_verified",
    }


def unsupported_claim_count(response: dict[str, Any]) -> int:
    """Claims or quotes the deterministic checks could not tie to the cited passages."""
    unsupported = sum(1 for check in response.get("claim_checks", []) if not check.get("supported"))
    unverified = sum(1 for check in response.get("quote_checks", []) if not check.get("verified"))
    return unsupported + unverified + len(response.get("rejected_evidence_ids", []))


def score_answer(
    question: GoldQuestion,
    facts: dict[str, Any],
    response: dict[str, Any],
    retrieved: set[tuple[str, int | None]] | None,
) -> dict[str, Any]:
    # Facts are checked against the prose and the declared claims; a model may state the
    # documented value in a claim rather than repeat it in the summary sentence.
    claim_text = " ".join(check.get("claim_text", "") for check in response.get("claim_checks", []))
    fact_check = check_facts(f"{response.get('answer', '')} {claim_text}", facts)
    status = response.get("answer_status")
    expected_statuses = facts.get("expected_statuses", [])
    expects_refusal = bool(facts.get("expect_refusal"))
    kind = answer_kind(question)
    refused = status == "insufficient_evidence"
    citation = citation_validity(response, question)
    # Declining is only a false refusal when it withholds an answer the documents give. For a
    # documented missing value, reporting the documented "N/A" is the answer, whatever the label.
    if expects_refusal:
        false_refusal = None
    elif kind == "documented_missing_value":
        false_refusal = (refused and not fact_check.passed) or None
    else:
        false_refusal = refused or None
    return {
        "id": question.id,
        "answerability": question.answerability,
        "answer_kind": kind,
        "answer_status": status,
        "status_as_expected": status in expected_statuses if expected_statuses else None,
        "retrieval_success": None if retrieved is None else retrieval_success(question, retrieved),
        "factual_auto_pass": fact_check.passed,
        "missing_fact_groups": fact_check.missing_groups,
        "forbidden_hits": fact_check.forbidden_hits,
        "citation": citation,
        "claim_support": claim_support(response),
        "unsupported_claims": unsupported_claim_count(response),
        "expects_refusal": expects_refusal,
        "refusal_correct": (refused and not fact_check.forbidden_hits) if expects_refusal else None,
        "documented_missing_value_reported": fact_check.passed if kind == "documented_missing_value" else None,
        "false_refusal": false_refusal,
        "verification_passed": bool(response.get("verification_passed")),
        "needs_manual_review": True,
    }


def failed_question(score: dict[str, Any]) -> bool:
    """Any automatic signal that warrants a rerun after a fix (never a final verdict)."""
    return bool(
        not score.get("factual_auto_pass")
        or not score.get("citation", {}).get("valid")
        or score.get("unsupported_claims")
        or score.get("false_refusal")
        or score.get("status_as_expected") is False
        or score.get("refusal_correct") is False
    )


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "passed": numerator,
        "total": denominator,
        "rate": round(numerator / denominator, 3) if denominator else None,
    }


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate rates; none of them is blended into a single quality number."""
    answerable = [s for s in scores if not s["expects_refusal"]]
    retrievable = [s for s in scores if s["retrieval_success"] is not None]
    cited = [s for s in scores if s["citation"]["covers_expected_source"] is not None and not s["expects_refusal"]]
    refusals = [s for s in scores if s["expects_refusal"]]
    cross = [s for s in scores if s["answerability"] == "cross_document"]
    missing_value = [s for s in scores if s.get("answer_kind") == "documented_missing_value"]
    return {
        "questions": len(scores),
        "retrieval_success": _rate(sum(1 for s in retrievable if s["retrieval_success"]), len(retrievable)),
        "factual_correctness_auto": _rate(sum(1 for s in answerable if s["factual_auto_pass"]), len(answerable)),
        "citation_validity": _rate(sum(1 for s in scores if s["citation"]["valid"]), len(scores)),
        "claim_support": _rate(
            sum(1 for s in scores if s.get("claim_support", {}).get("supported")), len(scores)
        ),
        "documented_missing_value_reported": _rate(
            sum(1 for s in missing_value if s["documented_missing_value_reported"]), len(missing_value)
        ),
        "citation_covers_expected_source": _rate(
            sum(1 for s in cited if s["citation"]["covers_expected_source"]), len(cited)
        ),
        "answers_with_unsupported_claims": _rate(
            sum(1 for s in scores if s["unsupported_claims"] > 0), len(scores)
        ),
        "unsupported_claim_total": sum(s["unsupported_claims"] for s in scores),
        "cross_document_reasoning": _rate(
            sum(1 for s in cross if s["factual_auto_pass"] and s["citation"]["covers_expected_source"]),
            len(cross),
        ),
        "appropriate_refusal": _rate(sum(1 for s in refusals if s["refusal_correct"]), len(refusals)),
        "false_refusals": _rate(sum(1 for s in answerable if s["false_refusal"]), len(answerable)),
        "status_as_expected": _rate(
            sum(1 for s in scores if s["status_as_expected"]),
            sum(1 for s in scores if s["status_as_expected"] is not None),
        ),
    }


ACTIONABLE_STATUSES = frozenset({"confirmed_contradiction", "potential_risk"})
NON_RISK_STATUSES = frozenset({"contractual_exception", "resolved_difference", "informational"})


def score_scenario(
    expectations: dict[str, Any], findings: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check an investigation scenario's expected signals against verified findings.

    ``expected_outcome`` is ``issue`` (a real problem should be reported) or
    ``no_actionable_risk`` (the documents explain the difference; reporting nothing, or reporting
    it as an exception, resolved difference or informational note, is correct, while an
    actionable risk at or above ``overflag_min_severity`` is over-flagging).

    ``outcome`` is one of: detected, missed (issue scenarios); recognized_non_risk,
    appropriate_absence (no finding at all about it), flagged_below_threshold (an actionable
    status below the over-flag severity; passes but needs review), overflagged
    (no-actionable-risk scenarios).
    """
    expected_outcome = expectations.get("expected_outcome", "issue")

    def text_of(finding: dict[str, Any]) -> str:
        return " ".join(
            [finding.get("title", ""), finding.get("explanation", ""), finding.get("uncertainty", "")]
        ).lower()

    def cited_files(finding: dict[str, Any]) -> set[str]:
        refs = (
            finding.get("supporting_evidence", [])
            + finding.get("contradicting_evidence", [])
            + finding.get("qualifying_evidence", [])
        )
        return {ref["document_filename"] for ref in refs if ref.get("document_filename")}

    def signals(pool: list[dict[str, Any]]) -> tuple[bool, bool, bool]:
        texts = [text_of(f) for f in pool]
        categories_ok = not expectations.get("categories_any") or any(
            f["category"] in expectations["categories_any"] for f in pool
        )
        required_files = set(expectations.get("cited_files_all", []))
        files_ok = not required_files or any(required_files <= cited_files(f) for f in pool)
        keywords_ok = all(
            any(keyword.lower() in text for text in texts) for keyword in expectations.get("keywords_all", [])
        )
        return categories_ok, files_ok, keywords_ok

    all_texts = [text_of(f) for f in findings]
    forbidden_hits = [
        pattern
        for pattern in expectations.get("forbidden_patterns", [])
        if any(re.search(pattern, text) for text in all_texts)
    ]
    forbidden_statuses = set(expectations.get("forbidden_statuses", []))
    status_hits = sorted({f["finding_status"] for f in findings if f["finding_status"] in forbidden_statuses})
    categories_ok, files_ok, keywords_ok = signals(findings)

    if expected_outcome == "no_actionable_risk":
        order = ("info", "low", "medium", "high", "critical")
        floor = order.index(expectations.get("overflag_min_severity", "medium"))
        overflags = [
            f for f in findings
            if f["finding_status"] in ACTIONABLE_STATUSES and order.index(f.get("severity", "low")) >= floor
        ]
        non_risk = [f for f in findings if f["finding_status"] in NON_RISK_STATUSES]
        recognized = bool(non_risk) and all(signals(non_risk)[1:])
        if overflags or status_hits:
            outcome = "overflagged"
        elif recognized:
            outcome = "recognized_non_risk"
        elif any(f["finding_status"] in ACTIONABLE_STATUSES for f in findings):
            outcome = "flagged_below_threshold"
        else:
            outcome = "appropriate_absence"
        detected = recognized
        passed = outcome != "overflagged" and not forbidden_hits
    else:
        overflags = []
        detected = bool(findings) and categories_ok and files_ok and keywords_ok
        outcome = "detected" if detected else "missed"
        passed = detected and not forbidden_hits and not status_hits

    return {
        "expected_outcome": expected_outcome,
        "outcome": outcome,
        "findings_returned": len(findings),
        "issue_detected": detected,
        "category_ok": categories_ok,
        "cites_expected_documents": files_ok,
        "keywords_ok": keywords_ok,
        "forbidden_pattern_hits": forbidden_hits,
        "forbidden_status_hits": status_hits,
        "overflagged_findings": [f.get("title", "") for f in overflags],
        "overclaim_free": not forbidden_hits and not status_hits and not overflags,
        "passed": passed,
        "needs_manual_review": True,
    }
