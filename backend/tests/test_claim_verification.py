"""Claim-level verification: each dimension is checked separately and none implies semantic truth.

Evidence text is copied from the synthetic sample documents. Model output is hand-written test
data (no provider is called); it reproduces baseline failures and the negative controls.
"""

from __future__ import annotations

import json

import pytest

from app.services.calculations import CalculationOperand, CalculationSpec
from app.services.extraction import BlockContentType, PdfPageLocator
from app.services.llm import GroundedQuote, LLMOutputFormatError, RawClaim, parse_grounded_json
from app.services.qa import (
    _polarity_conflict,
    _verify_claims,
    _verify_structured_claims,
    build_verification_summary,
    locate_quote,
)
from app.services.retrieval import RetrievedEvidence

POLICY_P1 = (
    "1. Purpose and scope\n"
    "This policy applies to all full-time employees of Orbital Works Private Limited who incur approved business travel\n"
    "expenses within India. Contractors are covered only when their contract expressly incorporates this policy.\n"
    "2. Approval\n"
    "Domestic travel must be approved by the employee\u2019s department head before booking.\n"
    "3. Air travel\n"
    "Business class is not reimbursable unless the CEO grants a written exception for a flight itinerary\n"
    "exceeding 8 hours.\n"
    "4. Hotel limits\nCity category\nMaximum nightly room rate (before tax)\nTier 1\nINR 6,500\nTier 2\nINR 4,500\n"
    "5. Meals and local transport\nMeal reimbursement is capped at INR 900 per day. Alcohol is not reimbursable."
)
POLICY_P2 = (
    "6. Expense submission\n"
    "Employees must submit claims through the expense portal within 15 calendar days after completing travel. Each\n"
    "claim must include itemised receipts, business purpose, dates and cost centre.\n"
    "8. Records and audit\nFinance retains submitted expense records for 7 years."
)
MINUTES = (
    "Finance Operations proposed raising the Tier 1 hotel limit to INR 7,200 per night. "
    "The proposal was deferred pending a cost analysis. No policy change was approved."
)


def _evidence(text: str, *, page: int, start: int = 1000) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=f"chunk-{page}-{start}",
        document_id="doc",
        filename="02_employee_travel_policy.pdf",
        chunk_index=0,
        block_index=0,
        char_start=start,
        char_end=start + len(text),
        text=text,
        token_count=len(text.split()),
        locator=PdfPageLocator(page),
        section=None,
        content_type=BlockContentType.TEXT,
        retrieval_channels=("lexical",),
        lexical_rank=1,
        lexical_score=1.0,
        semantic_rank=None,
        semantic_score=None,
        rrf_score=0.5,
    )


@pytest.fixture
def evidence() -> dict[str, RetrievedEvidence]:
    return {
        "E1": _evidence(POLICY_P1, page=1, start=100),
        "E2": _evidence(POLICY_P2, page=2, start=5000),
        "E3": _evidence(MINUTES, page=1, start=9000),
    }


def _verify(claims: list[RawClaim], evidence: dict[str, RetrievedEvidence]):  # noqa: ANN202
    checks, _ = _verify_structured_claims(claims, evidence)
    return checks


# ---------------------------------------------------------------- quote location


def test_whitespace_and_typography_matches_still_get_exact_source_offsets(evidence) -> None:
    text = evidence["E1"].text
    start, end, status = locate_quote(text, "who incur approved business travel expenses within India")
    assert status == "normalized_whitespace_match"
    assert text[start:end] == "who incur approved business travel\nexpenses within India"

    start, end, status = locate_quote(text, "approved by the employee's department head")
    assert status == "normalized_typography_match"
    assert text[start:end] == "approved by the employee\u2019s department head"

    assert locate_quote(text, "approved by the manager") is None
    assert locate_quote(text, "   ") is None


# ---------------------------------------------------------------- Q15 baseline false positive


def test_q15_bare_verdict_is_a_labelled_inference_not_a_verification_failure(evidence) -> None:
    answer = (
        "No, not automatically. The policy applies to full-time employees of Orbital Works Private Limited, "
        "and contractors are covered only when their contract expressly incorporates the policy."
    )
    checks, warnings = _verify_claims(answer, "answered", [("E1", evidence["E1"])])

    verdict, substantive = checks
    assert verdict.status == "verdict" and verdict.claim_type == "inference" and verdict.supported
    assert substantive.status == "heuristic_overlap" and substantive.supported
    assert not any("insufficient lexical overlap" in w for w in warnings)


def test_a_verdict_alone_is_not_accepted(evidence) -> None:
    checks, warnings = _verify_claims("No, not automatically.", "answered", [("E1", evidence["E1"])])
    assert [c.status for c in checks] == ["heuristic_no_overlap"]
    assert not checks[0].supported
    assert any("insufficient lexical overlap" in w for w in warnings)


def test_a_verdict_with_a_number_is_still_anchor_checked(evidence) -> None:
    checks, _ = _verify_claims(
        "Yes, 30 days. Contractors are covered only when their contract expressly incorporates this policy.",
        "answered",
        [("E1", evidence["E1"])],
    )
    assert checks[0].status == "anchor_not_found" and not checks[0].supported


# ---------------------------------------------------------------- documented facts


def test_documented_fact_with_authentic_relevant_quote_is_quote_verified(evidence) -> None:
    (check,) = _verify(
        [RawClaim("The Tier 1 nightly limit is INR 6,500.", "documented_fact", (GroundedQuote("E1", "INR 6,500"),))],
        evidence,
    )
    assert check.status == "quote_verified" and check.supported
    assert check.relevance == "overlap"
    assert (check.quotes_verified, check.quotes_total) == (1, 1)


def test_irrelevant_authentic_citation_is_not_support(evidence) -> None:
    (check,) = _verify(
        [
            RawClaim(
                "Meal reimbursement has a daily cap.",
                "documented_fact",
                (GroundedQuote("E2", "Finance retains submitted expense records for 7 years."),),
            )
        ],
        evidence,
    )
    assert check.status == "irrelevant_evidence" and not check.supported
    assert check.quotes_verified == 1  # the quote is authentic; it just does not support the claim


def test_unsupported_paraphrase_is_rejected(evidence) -> None:
    paraphrased, unquoted = _verify(
        [
            RawClaim(
                "Business class can be claimed on long flights.",
                "documented_fact",
                (GroundedQuote("E1", "Business class may be claimed on long flights"),),
            ),
            RawClaim("Business class can be claimed on long flights.", "documented_fact", (GroundedQuote("E1", ""),)),
        ],
        evidence,
    )
    assert paraphrased.status == "unsupported" and "not found" in (paraphrased.detail or "")
    assert unquoted.status == "unsupported" and "verbatim quote" in (unquoted.detail or "")


def test_fabricated_number_next_to_an_authentic_quote_is_rejected(evidence) -> None:
    (check,) = _verify(
        [
            RawClaim(
                "Meals are capped at INR 1,200 per day.",
                "documented_fact",
                (GroundedQuote("E1", "Meal reimbursement is capped at INR 900 per day."),),
            )
        ],
        evidence,
    )
    assert check.status == "unsupported" and "1,200" in check.unmatched_anchors


def test_numbers_must_come_from_the_claims_own_evidence(evidence) -> None:
    (check,) = _verify(
        [RawClaim("Claims are due within 15 calendar days.", "documented_fact", (GroundedQuote("E1", "Tier 1"),))],
        evidence,
    )
    assert check.status == "unsupported" and "15" in check.unmatched_anchors


def test_polarity_conflict_between_claim_and_quote(evidence) -> None:
    (check,) = _verify(
        [
            RawClaim(
                "Business class is reimbursable for employees.",
                "documented_fact",
                (GroundedQuote("E1", "Business class is not reimbursable"),),
            )
        ],
        evidence,
    )
    assert check.status == "polarity_conflict" and not check.supported


def test_polarity_check_accepts_matching_negation_and_flags_reversed_negation() -> None:
    assert not _polarity_conflict("The proposal was not approved.", ["No policy change was approved."])
    assert _polarity_conflict("The increase was approved.", ["No policy change was approved."])
    assert _polarity_conflict("Travel is not approved.", ["Domestic travel must be approved by the head."])
    assert not _polarity_conflict("Travel is booked early.", ["Domestic travel must be approved by the head."])


def test_unknown_evidence_ids_are_reported_per_claim(evidence) -> None:
    (check,) = _verify(
        [RawClaim("The limit is INR 6,500.", "documented_fact", (GroundedQuote("E9", "INR 6,500"),))], evidence
    )
    assert check.status == "invalid_evidence" and check.evidence_ids == ("E9",)


# ---------------------------------------------------------------- derived calculations


def _difference_claim(text: str, result: str) -> RawClaim:
    return RawClaim(
        text,
        "derived_calculation",
        (GroundedQuote("E3", "INR 7,200"), GroundedQuote("E1", "INR 6,500")),
        CalculationSpec(
            "subtract",
            (
                CalculationOperand("INR 7,200", "E3", "raising the Tier 1 hotel limit to INR 7,200"),
                CalculationOperand("INR 6,500", "E1", "Tier 1\nINR 6,500"),
            ),
            result,
        ),
    )


def test_declared_difference_inr_700_is_calculation_verified(evidence) -> None:
    (check,) = _verify([_difference_claim("The proposal would raise the Tier 1 limit by INR 700.", "INR 700")], evidence)
    assert check.status == "calculation_verified" and check.supported
    assert check.calculation is not None and check.calculation.verified
    assert check.calculation.computed_result == "INR 700"


def test_undeclared_derived_number_is_not_accepted(evidence) -> None:
    (check,) = _verify(
        [
            RawClaim(
                "The proposal would raise the Tier 1 limit by INR 700.",
                "documented_fact",
                (GroundedQuote("E3", "INR 7,200"),),
            )
        ],
        evidence,
    )
    assert check.status == "unsupported" and "700" in check.unmatched_anchors


def test_wrong_arithmetic_and_restated_results_are_rejected(evidence) -> None:
    wrong, mismatch = _verify(
        [
            _difference_claim("The proposal would raise the Tier 1 limit by INR 800.", "INR 800"),
            _difference_claim("The proposal would raise the Tier 1 limit by INR 750.", "INR 700"),
        ],
        evidence,
    )
    assert wrong.status == "calculation_failed" and wrong.calculation is not None
    assert wrong.calculation.status == "arithmetic_mismatch"
    assert mismatch.status == "unsupported"


def test_derived_claim_without_declared_calculation_is_unsupported(evidence) -> None:
    (check,) = _verify(
        [RawClaim("The difference is INR 700.", "derived_calculation", (GroundedQuote("E3", "INR 7,200"),))],
        evidence,
    )
    assert check.status == "unsupported" and "declared calculation" in (check.detail or "")


# ---------------------------------------------------------------- inferences and gaps


def test_inference_is_labelled_not_verified(evidence) -> None:
    labelled, unanchored, invented = _verify(
        [
            RawClaim("A contractor without that clause cannot rely on the policy.", "inference", (GroundedQuote("E1", ""),)),
            RawClaim("A contractor without that clause cannot rely on the policy.", "inference", ()),
            RawClaim("Contractors usually wait 30 days.", "inference", (GroundedQuote("E1", ""),)),
        ],
        evidence,
    )
    assert labelled.status == "inference_declared" and labelled.supported
    assert unanchored.status == "unsupported"
    assert invented.status == "unsupported" and "30" in invented.unmatched_anchors


def test_gap_statements_may_reference_any_supplied_passage_but_not_invent_values(evidence) -> None:
    ok, invented = _verify(
        [
            RawClaim("No contractor contract was supplied, so incorporation cannot be confirmed.", "missing_evidence", ()),
            RawClaim("The cost analysis due on 12 March 2027 is not in the evidence.", "uncertainty", ()),
        ],
        evidence,
    )
    assert ok.status == "gap_statement" and ok.supported
    assert invented.status == "unsupported"


# ---------------------------------------------------------------- summary and parsing


def test_summary_reports_dimensions_separately_and_never_claims_entailment(evidence) -> None:
    checks = _verify(
        [
            RawClaim("The Tier 1 nightly limit is INR 6,500.", "documented_fact", (GroundedQuote("E1", "INR 6,500"),)),
            _difference_claim("The proposal would raise the Tier 1 limit by INR 700.", "INR 700"),
            RawClaim("A contractor without that clause cannot rely on the policy.", "inference", (GroundedQuote("E1", ""),)),
            RawClaim("Meals are capped at INR 1,200.", "documented_fact", (GroundedQuote("E1", "INR 900"),)),
        ],
        evidence,
    )
    summary = build_verification_summary("structured_claims", [], [], checks).as_dict()
    assert summary["semantic_entailment"] == "not_verified"
    assert summary["claims_by_type"] == {"documented_fact": 2, "derived_calculation": 1, "inference": 1}
    assert (summary["factual_claims_supported"], summary["factual_claims_total"]) == (2, 3)
    assert (summary["calculations_verified"], summary["calculations_total"]) == (1, 1)
    assert summary["unsupported_claims"] == 1


def test_parser_reads_claims_and_derives_citations_and_quotes() -> None:
    raw = parse_grounded_json(
        json.dumps(
            {
                "answer": "The proposal would add INR 700.",
                "answer_status": "answered",
                "claims": [
                    {
                        "text": "The proposal would add INR 700.",
                        "claim_type": "Derived_Calculation",
                        "evidence": [{"evidence_id": "E3", "quote": "INR 7,200"}],
                        "calculation": {
                            "operation": "SUBTRACT",
                            "operands": [
                                {"value": "INR 7,200", "evidence_id": "E3", "quote": "INR 7,200"},
                                {"value": "INR 6,500", "evidence_id": "E1", "quote": "INR 6,500"},
                            ],
                            "result": "INR 700",
                        },
                    }
                ],
                "uncertainty_or_gaps": None,
                "warnings": [],
            }
        )
    )
    (claim,) = raw.claims
    assert claim.claim_type == "derived_calculation"
    assert claim.calculation is not None and claim.calculation.operation == "subtract"
    assert set(raw.cited_evidence_ids) == {"E3", "E1"}
    assert GroundedQuote("E3", "INR 7,200") in raw.supporting_quotes

    with pytest.raises(LLMOutputFormatError):
        parse_grounded_json(
            json.dumps({"answer": "x", "answer_status": "answered", "claims": [{"text": "x", "claim_type": "opinion"}]})
        )
