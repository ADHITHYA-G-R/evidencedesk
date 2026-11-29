"""Deterministic verification of bounded, declared calculations.

A derived number (for example the INR 700 difference between INR 6,500 and INR 7,200) is accepted
only when the model declares it as a calculation with:

- a supported operation (no expressions are parsed or evaluated, and no code is executed);
- every operand quoted verbatim from a supplied evidence passage, with the operand value present
  in that quote;
- compatible units (currencies are never mixed; percentages are only used where they make sense);
- a declared result that the operation reproduces exactly at the result's own precision.

A number is never accepted merely because some combination of source values happens to produce it:
nothing here searches for combinations, and an undeclared number stays unverified.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, DivisionByZero, InvalidOperation

SUPPORTED_OPERATIONS = (
    "add",
    "subtract",
    "multiply",
    "divide",
    "percentage_change",
    "percentage_of",
)
MAX_OPERANDS = 6
_MAX_DIGITS = 18

_WS = re.compile(r"\s+")
_NUMBER = re.compile(
    r"(?<![\w.])"
    r"(?P<sign>[-\u2212])?"
    r"(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?![\w])"
)
_CURRENCY_BEFORE = re.compile(r"(INR|USD|EUR|GBP|AUD|CAD|SGD|AED|Rs\.?|\u20b9|\$|\u20ac|\u00a3)\s*$", re.I)
_CURRENCY_AFTER = re.compile(r"^\s*(INR|USD|EUR|GBP|AUD|CAD|SGD|AED)\b", re.I)
_PERCENT_AFTER = re.compile(r"^\s*(%|per\s*cent\b|percent\b)", re.I)
_UNIT_AFTER = re.compile(
    r"^\s*(kPa|Pa|MPa|mm|cm|km|kg|mg|g|ml|l|kWh|kW|MW|hours?|hrs?|minutes?|mins?|seconds?|days?|"
    r"weeks?|months?|years?|\u00b5S/cm|uS/cm)(?![A-Za-z])",
)
_CURRENCY_ALIASES = {"RS": "INR", "RS.": "INR", "\u20b9": "INR", "$": "USD", "\u20ac": "EUR", "\u00a3": "GBP"}
_UNIT_ALIASES = {
    "hour": "hours", "hr": "hours", "hrs": "hours", "minute": "minutes", "min": "minutes", "mins": "minutes",
    "second": "seconds", "day": "days", "week": "weeks", "month": "months", "year": "years", "us/cm": "\u00b5s/cm",
}


@dataclass(frozen=True, slots=True)
class Quantity:
    value: Decimal
    unit: str | None  # "INR", "USD", "%", "kpa", "days", ... or None when no unit is written
    decimals: int
    raw: str


@dataclass(frozen=True, slots=True)
class CalculationOperand:
    value_text: str
    evidence_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class CalculationSpec:
    operation: str
    operands: tuple[CalculationOperand, ...]
    result_text: str


@dataclass(frozen=True, slots=True)
class OperandCheck:
    evidence_id: str
    value_text: str
    status: str  # "verified" | "invalid_evidence_id" | "quote_not_found" | "value_not_in_quote" | "unparseable"
    verified: bool


@dataclass(frozen=True, slots=True)
class CalculationCheck:
    operation: str
    status: str  # "verified" or the first failure reason
    verified: bool
    declared_result: str
    computed_result: str | None
    result_unit: str | None
    detail: str
    operand_checks: tuple[OperandCheck, ...]
    result_value: Decimal | None = None


def _normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _unit_near(text: str, start: int, end: int) -> str | None:
    before = _CURRENCY_BEFORE.search(text[max(0, start - 6) : start])
    if before:
        token = before.group(1).upper()
        return _CURRENCY_ALIASES.get(token, token)
    after_text = text[end : end + 16]
    if _PERCENT_AFTER.match(after_text):
        return "%"
    currency = _CURRENCY_AFTER.match(after_text)
    if currency:
        return currency.group(1).upper()
    unit = _UNIT_AFTER.match(after_text)
    if unit:
        token = unit.group(1).lower()
        return _UNIT_ALIASES.get(token, token)
    return None


def find_quantities(text: str) -> list[Quantity]:
    """Every number in ``text`` with its adjacent unit. Grouping separators are removed exactly."""
    found: list[Quantity] = []
    for match in _NUMBER.finditer(text):
        digits = match.group("num").replace(",", "")
        if len(digits.replace(".", "")) > _MAX_DIGITS:
            continue
        try:
            value = Decimal(digits)
        except InvalidOperation:
            continue
        if match.group("sign"):
            value = -value
        decimals = len(digits.split(".", 1)[1]) if "." in digits else 0
        found.append(Quantity(value, _unit_near(text, match.start(), match.end()), decimals, match.group(0)))
    return found


def parse_quantity(text: str) -> Quantity | None:
    """The single number in ``text`` (for example ``"INR 7,200"`` or ``"10.77%"``), else None."""
    quantities = find_quantities(text)
    return quantities[0] if len(quantities) == 1 else None


def _operand_quantity(
    operand: CalculationOperand, evidence_text_by_id: Mapping[str, str]
) -> tuple[OperandCheck, Quantity | None]:
    def fail(status: str) -> tuple[OperandCheck, None]:
        return OperandCheck(operand.evidence_id, operand.value_text, status, False), None

    declared = parse_quantity(operand.value_text)
    if declared is None:
        return fail("unparseable")
    evidence = evidence_text_by_id.get(operand.evidence_id)
    if evidence is None:
        return fail("invalid_evidence_id")
    quote = operand.quote or ""
    if not quote.strip() or (quote not in evidence and _normalize_ws(quote) not in _normalize_ws(evidence)):
        return fail("quote_not_found")
    in_quote = [q for q in find_quantities(quote) if q.value == declared.value]
    if not in_quote:
        return fail("value_not_in_quote")
    unit = declared.unit or in_quote[0].unit
    return (
        OperandCheck(operand.evidence_id, operand.value_text, "verified", True),
        Quantity(declared.value, unit, declared.decimals, declared.raw),
    )


def _same_unit(units: Sequence[str | None]) -> tuple[bool, str | None]:
    known = {unit for unit in units if unit is not None}
    if len(known) > 1:
        return False, None
    return True, next(iter(known), None)


def _compute(operation: str, quantities: Sequence[Quantity]) -> tuple[Decimal, str | None]:
    values = [q.value for q in quantities]
    units = [q.unit for q in quantities]
    if operation in ("add", "subtract"):
        if len(values) < 2:
            raise ValueError("needs at least two operands")
        if "%" in units and any(u not in ("%", None) for u in units):
            raise ArithmeticError("cannot add or subtract a percentage and a quantity")
        compatible, unit = _same_unit(units)
        if not compatible:
            raise ArithmeticError(f"incompatible units {sorted({u for u in units if u})}")
        result = values[0]
        for value in values[1:]:
            result = result + value if operation == "add" else result - value
        return result, unit
    if operation == "multiply":
        if len(values) < 2:
            raise ValueError("needs at least two operands")
        dimensional = [u for u in units if u not in (None, "%")]
        if len(dimensional) > 1:
            raise ArithmeticError("multiplying two quantities that both carry units is not supported")
        result = Decimal(1)
        for value, unit in zip(values, units, strict=True):
            result *= value / 100 if unit == "%" else value
        return result, dimensional[0] if dimensional else None
    if operation == "divide":
        if len(values) != 2:
            raise ValueError("needs exactly two operands")
        numerator, denominator = quantities
        if denominator.value == 0:
            raise DivisionByZero("division by zero")
        if numerator.unit and denominator.unit:
            if numerator.unit != denominator.unit:
                raise ArithmeticError("dividing quantities with different units is not supported")
            return numerator.value / denominator.value, None
        return numerator.value / denominator.value, numerator.unit if not denominator.unit else None
    if operation == "percentage_change":
        if len(values) != 2:
            raise ValueError("needs exactly two operands (original, new)")
        compatible, _ = _same_unit(units)
        if not compatible:
            raise ArithmeticError(f"incompatible units {sorted({u for u in units if u})}")
        if values[0] == 0:
            raise DivisionByZero("percentage change from zero")
        return (values[1] - values[0]) / values[0] * 100, "%"
    if operation == "percentage_of":
        if len(values) != 2:
            raise ValueError("needs exactly two operands (percentage, base)")
        percent = [q for q in quantities if q.unit == "%"]
        if len(percent) != 1:
            raise ArithmeticError("exactly one operand must be a percentage")
        base = next(q for q in quantities if q is not percent[0])
        return base.value * percent[0].value / 100, base.unit
    raise ValueError(f"unsupported operation '{operation}'")


def _render(value: Decimal, unit: str | None) -> str:
    text = f"{value:,f}"
    if unit == "%":
        return f"{text}%"
    if unit and unit.isupper():
        return f"{unit} {text}"
    return f"{text} {unit}" if unit else text


def verify_calculation(spec: CalculationSpec, evidence_text_by_id: Mapping[str, str]) -> CalculationCheck:
    def result(status: str, detail: str, checks=(), computed=None, unit=None, value=None):  # noqa: ANN001, ANN202
        return CalculationCheck(
            operation=spec.operation,
            status=status,
            verified=status == "verified",
            declared_result=spec.result_text,
            computed_result=computed,
            result_unit=unit,
            detail=detail,
            operand_checks=tuple(checks),
            result_value=value,
        )

    if spec.operation not in SUPPORTED_OPERATIONS:
        return result("unsupported_operation", f"Operation '{spec.operation}' is not supported.")
    if not 1 <= len(spec.operands) <= MAX_OPERANDS:
        return result("malformed", f"A calculation needs 1 to {MAX_OPERANDS} operands.")
    declared = parse_quantity(spec.result_text)
    if declared is None:
        return result("malformed", "The declared result must contain exactly one number.")

    checks: list[OperandCheck] = []
    quantities: list[Quantity] = []
    for operand in spec.operands:
        check, quantity = _operand_quantity(operand, evidence_text_by_id)
        checks.append(check)
        if quantity is not None:
            quantities.append(quantity)
    failed = next((c for c in checks if not c.verified), None)
    if failed is not None:
        return result(failed.status, f"Operand '{failed.value_text}' ({failed.evidence_id}) is not source-backed.", checks)

    try:
        computed, unit = _compute(spec.operation, quantities)
    except (ArithmeticError, ValueError) as exc:
        status = "unit_mismatch" if "unit" in str(exc) or "percentage" in str(exc) else "malformed"
        return result(status, str(exc).capitalize() + ".", checks)

    exponent = Decimal(1).scaleb(-declared.decimals)
    rounded = computed.quantize(exponent, rounding=ROUND_HALF_UP)
    if declared.unit and unit and declared.unit != unit:
        return result("unit_mismatch", f"Declared unit {declared.unit} differs from computed unit {unit}.",
                      checks, _render(rounded, unit), unit)
    if rounded != declared.value:
        return result("arithmetic_mismatch", f"The operation gives {_render(rounded, unit)}, not {spec.result_text}.",
                      checks, _render(rounded, unit), unit)
    return result("verified", f"Reproduced {_render(rounded, unit)} from {len(quantities)} source-backed operand(s).",
                  checks, _render(rounded, unit), unit, declared.value)


__all__ = [
    "MAX_OPERANDS",
    "SUPPORTED_OPERATIONS",
    "CalculationCheck",
    "CalculationOperand",
    "CalculationSpec",
    "OperandCheck",
    "Quantity",
    "find_quantities",
    "parse_quantity",
    "verify_calculation",
]
