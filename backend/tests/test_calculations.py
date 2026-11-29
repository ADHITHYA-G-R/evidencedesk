"""Deterministic calculation verification (no model involved)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.services.calculations import (
    CalculationOperand,
    CalculationSpec,
    find_quantities,
    parse_quantity,
    verify_calculation,
)

POLICY = "Tier 1\nINR 6,500\nTier 2\nINR 4,500"
MINUTES = "Daniel proposed raising the Tier 1 ceiling from INR 6,500 to INR 7,200 per night."
EVIDENCE = {"E1": POLICY, "E2": MINUTES, "E3": "Budget USD 48,000; discount 12.5% applies.", "E4": "Rate 1,25,000"}


def spec(operation: str, operands: list[tuple[str, str, str]], result: str) -> CalculationSpec:
    return CalculationSpec(operation, tuple(CalculationOperand(v, e, q) for v, e, q in operands), result)


def test_quantities_keep_units_separators_and_precision() -> None:
    assert [(q.value, q.unit) for q in find_quantities("from INR 6,500 to \u20b97,200")] == [
        (Decimal("6500"), "INR"),
        (Decimal("7200"), "INR"),
    ]
    assert parse_quantity("1,25,000").value == Decimal("125000")  # Indian digit grouping
    q = parse_quantity("10.77%")
    assert (q.value, q.unit, q.decimals) == (Decimal("10.77"), "%", 2)
    assert parse_quantity("38 kPa").unit == "kpa"
    assert parse_quantity("USD 48,000").unit == "USD"
    assert parse_quantity("6,500 and 7,200") is None  # ambiguous: two numbers


def test_valid_difference_from_the_baseline_case_is_verified() -> None:
    check = verify_calculation(
        spec("subtract", [("INR 7,200", "E2", "to INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "INR 700"),
        EVIDENCE,
    )
    assert check.verified, check.detail
    assert check.result_value == Decimal("700") and check.result_unit == "INR"


@pytest.mark.parametrize(
    ("operation", "operands", "result"),
    [
        ("add", [("INR 6,500", "E1", "INR 6,500"), ("INR 4,500", "E1", "INR 4,500")], "INR 11,000"),
        ("percentage_change", [("6,500", "E1", "INR 6,500"), ("7,200", "E2", "INR 7,200")], "10.77%"),
        ("percentage_change", [("6,500", "E1", "INR 6,500"), ("7,200", "E2", "INR 7,200")], "10.8%"),
        ("percentage_of", [("12.5%", "E3", "discount 12.5%"), ("USD 48,000", "E3", "USD 48,000")], "USD 6,000"),
        ("multiply", [("INR 6,500", "E1", "INR 6,500"), ("3", "E5", "3 nights")], "INR 19,500"),
        ("divide", [("USD 48,000", "E3", "USD 48,000"), ("4", "E5", "3 nights or 4 rooms")], "USD 12,000"),
        ("divide", [("INR 7,200", "E2", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "1.11"),
    ],
)
def test_supported_operations_reproduce_declared_results(operation, operands, result) -> None:  # noqa: ANN001
    evidence = {**EVIDENCE, "E5": "3 nights or 4 rooms"}
    check = verify_calculation(spec(operation, operands, result), evidence)
    assert check.verified, check.detail


def test_wrong_arithmetic_and_wrong_rounding_are_rejected() -> None:
    wrong = verify_calculation(
        spec("subtract", [("INR 7,200", "E2", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "INR 800"), EVIDENCE
    )
    assert wrong.status == "arithmetic_mismatch" and "INR 700" in wrong.detail
    rounding = verify_calculation(
        spec("percentage_change", [("6,500", "E1", "INR 6,500"), ("7,200", "E2", "INR 7,200")], "10.76%"), EVIDENCE
    )
    assert rounding.status == "arithmetic_mismatch"


@pytest.mark.parametrize(
    ("operands", "status"),
    [
        ([("INR 7,500", "E2", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "value_not_in_quote"),
        ([("INR 7,200", "E2", "INR 7,200 approved"), ("INR 6,500", "E1", "INR 6,500")], "quote_not_found"),
        ([("INR 7,200", "E9", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "invalid_evidence_id"),
        ([("about seven thousand", "E2", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "unparseable"),
    ],
)
def test_operands_must_be_quoted_from_supplied_evidence(operands, status) -> None:  # noqa: ANN001
    check = verify_calculation(spec("subtract", operands, "INR 700"), EVIDENCE)
    assert not check.verified and check.status == status


def test_unit_and_operation_rules() -> None:
    mixed = verify_calculation(
        spec("add", [("USD 48,000", "E3", "USD 48,000"), ("INR 6,500", "E1", "INR 6,500")], "54,500"), EVIDENCE
    )
    assert mixed.status == "unit_mismatch"
    declared_unit = verify_calculation(
        spec("subtract", [("INR 7,200", "E2", "INR 7,200"), ("INR 6,500", "E1", "INR 6,500")], "USD 700"), EVIDENCE
    )
    assert declared_unit.status == "unit_mismatch"
    percent_plus_money = verify_calculation(
        spec("add", [("12.5%", "E3", "12.5%"), ("USD 48,000", "E3", "USD 48,000")], "48,012.5"), EVIDENCE
    )
    assert percent_plus_money.status == "unit_mismatch"
    assert verify_calculation(spec("evaluate", [("1", "E1", "Tier 1")], "1"), EVIDENCE).status == "unsupported_operation"
    zero = verify_calculation(spec("divide", [("6,500", "E1", "INR 6,500"), ("0", "E6", "0 nights")], "1"), {**EVIDENCE, "E6": "0 nights"})
    assert zero.status == "malformed"
    too_many = spec("add", [("1", "E1", "Tier 1")] * 7, "7")
    assert verify_calculation(too_many, EVIDENCE).status == "malformed"


def test_no_expression_evaluation_is_possible() -> None:
    hostile = spec("add", [("__import__('os').system('x')", "E1", "INR 6,500"), ("1", "E1", "Tier 1")], "2")
    check = verify_calculation(hostile, EVIDENCE)
    assert check.status == "unparseable" and not check.verified
