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


def citation_validity(response: dict[str, Any], question: GoldQuestion) -> dict[str, Any]:
    """Machine-checkable citation properties of one /qa response.

    ``valid`` means every cited ID was supplied, every quote was found verbatim in its passage,
    and an answered question cites at least one passage. ``covers_expected_source`` additionally
    checks that the expected document was cited. Neither proves the passage supports the claim.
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
        bool(response.get("verification_passed"))
        and not rejected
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
    fact_check = check_facts(response.get("answer", ""), facts)
    status = response.get("answer_status")
    expected_statuses = facts.get("expected_statuses", [])
    expects_refusal = bool(facts.get("expect_refusal"))
    refused = status == "insufficient_evidence"
    citation = citation_validity(response, question)
    return {
        "id": question.id,
        "answerability": question.answerability,
        "answer_status": status,
        "status_as_expected": status in expected_statuses if expected_statuses else None,
        "retrieval_success": None if retrieved is None else retrieval_success(question, retrieved),
        "factual_auto_pass": fact_check.passed,
        "missing_fact_groups": fact_check.missing_groups,
        "forbidden_hits": fact_check.forbidden_hits,
        "citation": citation,
        "unsupported_claims": unsupported_claim_count(response),
        "expects_refusal": expects_refusal,
        "refusal_correct": (refused and not fact_check.forbidden_hits) if expects_refusal else None,
        "false_refusal": (refused and not expects_refusal) or None,
        "verification_passed": bool(response.get("verification_passed")),
        "needs_manual_review": True,
    }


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
    return {
        "questions": len(scores),
        "retrieval_success": _rate(sum(1 for s in retrievable if s["retrieval_success"]), len(retrievable)),
        "factual_correctness_auto": _rate(sum(1 for s in answerable if s["factual_auto_pass"]), len(answerable)),
        "citation_validity": _rate(sum(1 for s in scores if s["citation"]["valid"]), len(scores)),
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


def score_scenario(
    expectations: dict[str, Any], findings: list[dict[str, Any]]
) -> dict[str, Any]:
    """Check an investigation scenario's expected signals against verified findings."""
    texts = [
        " ".join(
            [
                finding.get("title", ""),
                finding.get("explanation", ""),
                finding.get("uncertainty", ""),
            ]
        ).lower()
        for finding in findings
    ]

    def cited_files(finding: dict[str, Any]) -> set[str]:
        refs = finding.get("supporting_evidence", []) + finding.get("contradicting_evidence", [])
        return {ref["document_filename"] for ref in refs}

    categories_ok = not expectations.get("categories_any") or any(
        finding["category"] in expectations["categories_any"] for finding in findings
    )
    required_files = set(expectations.get("cited_files_all", []))
    files_ok = not required_files or any(required_files <= cited_files(finding) for finding in findings)
    keywords_ok = all(
        any(keyword.lower() in text for text in texts) for keyword in expectations.get("keywords_all", [])
    )
    forbidden_hits = [
        pattern
        for pattern in expectations.get("forbidden_patterns", [])
        if any(re.search(pattern, text) for text in texts)
    ]
    forbidden_statuses = set(expectations.get("forbidden_statuses", []))
    status_hits = sorted(
        {f["finding_status"] for f in findings if f["finding_status"] in forbidden_statuses}
    )
    no_findings_ok = expectations.get("allow_no_findings", False)
    detected = bool(findings) and categories_ok and files_ok and keywords_ok
    return {
        "findings_returned": len(findings),
        "issue_detected": detected,
        "category_ok": categories_ok,
        "cites_expected_documents": files_ok,
        "keywords_ok": keywords_ok,
        "forbidden_pattern_hits": forbidden_hits,
        "forbidden_status_hits": status_hits,
        "overclaim_free": not forbidden_hits and not status_hits,
        "passed": (detected or (no_findings_ok and not findings)) and not forbidden_hits and not status_hits,
        "needs_manual_review": True,
    }
