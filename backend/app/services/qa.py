"""Grounded question answering and post-generation citation/claim verification.

Verification is deterministic and deliberately narrow. Per claim it establishes, separately:
evidence identity (the cited IDs were supplied), quote authenticity (each quote occurs in its
passage, located by exact offsets), source locators (offsets fall inside the cited passage),
lexical claim-to-quote relevance, declared-calculation arithmetic and polarity agreement. It never
establishes semantic entailment: a claim whose quote matched is "quote-verified", not "true".
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.access import Principal
from app.services.calculations import CalculationCheck, find_quantities, verify_calculation
from app.services.embeddings import EmbeddingProvider, build_embedding_provider
from app.services.extraction import BlockContentType, SectionInfo, SourceLocator
from app.services.llm import (
    LLMModelIdentity,
    LLMProvider,
    LLMUnavailableError,
    LLMUsage,
    PromptEvidenceItem,
    RawClaim,
    RawGroundedLLMResponse,
    build_llm_provider,
)
from app.services.retrieval import (
    RetrievalMode,
    RetrievedEvidence,
    configured_context,
    retrieve_evidence,
)

_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ANCHOR_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b|\b[A-Z]{2,}(?:-\d+)+\b")
_WORD_RE = re.compile(r"[a-z0-9]+")

_CLAIM_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)
_NEGATION_OR_DEFERRAL_CUES = (
    "no policy change",
    "not approved",
    "deferred",
    "not reimbursable",
    "cannot be",
    "never",
    "n/a",
    "unless",
    "only when",
)

VERIFICATION_LIMITATIONS = (
    "Automated checks confirm that cited evidence IDs were supplied, that quotes occur verbatim "
    "at exact source offsets, that numbers and codes in each claim appear in that claim's own "
    "evidence or in a reproduced declared calculation, and that claims share wording and polarity "
    "with their quotes. They do not establish semantic entailment or legal meaning: a "
    "quote-verified claim may still be a wrong reading of its source. Inferences are labelled, not "
    "verified. Review the cited passages for anything that matters."
)

SUPPORTED_CLAIM_STATUSES = frozenset(
    {"quote_verified", "calculation_verified", "inference_declared", "gap_statement", "heuristic_overlap", "verdict"}
)
_FACTUAL_TYPES = frozenset({"documented_fact", "derived_calculation"})
_NEGATION_TOKENS = frozenset(
    {"no", "not", "never", "without", "cannot", "deferred", "pending", "rejected", "unless", "only", "n/a",
     "unavailable", "unapproved", "neither", "nor", "none"}
)
_POLARITY_HEADS = (
    "approved", "confirmed", "reimbursable", "permitted", "allowed", "covered", "required", "applicable",
    "apply", "applies", "valid", "effective", "signed", "authorized", "authorised", "completed", "included",
)
_NEGATED_HEAD_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|n't)\b(?:\W+\w+){0,4}?\W+(" + "|".join(_POLARITY_HEADS) + r")\b",
    re.IGNORECASE,
)
_HEAD_RE = re.compile(r"\b(" + "|".join(_POLARITY_HEADS) + r")\b", re.IGNORECASE)
_VERDICT_RE = re.compile(r"^\s*(yes|no)\b", re.IGNORECASE)
_TYPOGRAPHY = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                             "\u2014": "-", "\u00a0": " ", "\u2212": "-"})


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    evidence_id: str
    chunk_id: str
    document_id: str
    filename: str
    block_index: int
    char_start: int
    char_end: int
    locator: SourceLocator
    section: SectionInfo | None
    content_type: BlockContentType
    excerpt: str
    retrieval_channels: tuple[str, ...]
    lexical_score: float | None
    semantic_score: float | None
    rrf_score: float
    # Verified quotes attached to this passage, so viewers lead with the supporting text.
    quotes: tuple["VerifiedQuoteCheck", ...] = ()


@dataclass(frozen=True, slots=True)
class VerifiedQuoteCheck:
    evidence_id: str
    quote: str
    # "exact_match" | "normalized_whitespace_match" | "normalized_typography_match"
    # | "invalid_evidence_id" | "unverified_not_found" | "empty_quote"
    status: str
    verified: bool
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    claim_text: str
    supported: bool
    matched_evidence_ids: tuple[str, ...]
    unmatched_anchors: tuple[str, ...]
    warning: str | None = None
    # "unclassified" when the model gave no claim structure (sentence heuristic).
    claim_type: str = "unclassified"
    # quote_verified | calculation_verified | inference_declared | gap_statement | verdict
    # | heuristic_overlap | unsupported | invalid_evidence | irrelevant_evidence
    # | polarity_conflict | calculation_failed
    status: str = "heuristic_overlap"
    evidence_ids: tuple[str, ...] = ()
    quotes_verified: int = 0
    quotes_total: int = 0
    relevance: str = "not_assessed"  # overlap | no_overlap | not_applicable | not_assessed
    calculation: CalculationCheck | None = None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationSummary:
    """Separately reported verification dimensions; none of them is semantic entailment."""

    method: str  # structured_claims | sentence_heuristic | none
    evidence_ids_valid: bool
    rejected_evidence_ids: tuple[str, ...]
    quotes_verified: int
    quotes_total: int
    quotes_with_exact_offsets: int
    claims_total: int
    claims_by_type: dict[str, int]
    factual_claims_supported: int
    factual_claims_total: int
    calculations_verified: int
    calculations_total: int
    inferences: int
    unsupported_claims: int
    semantic_entailment: str = "not_verified"
    claim_statuses: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "evidence_ids_valid": self.evidence_ids_valid,
            "rejected_evidence_ids": list(self.rejected_evidence_ids),
            "quotes_verified": self.quotes_verified,
            "quotes_total": self.quotes_total,
            "quotes_with_exact_offsets": self.quotes_with_exact_offsets,
            "claims_total": self.claims_total,
            "claims_by_type": dict(self.claims_by_type),
            "factual_claims_supported": self.factual_claims_supported,
            "factual_claims_total": self.factual_claims_total,
            "calculations_verified": self.calculations_verified,
            "calculations_total": self.calculations_total,
            "inferences": self.inferences,
            "unsupported_claims": self.unsupported_claims,
            "semantic_entailment": self.semantic_entailment,
            "claim_statuses": dict(self.claim_statuses),
        }


@dataclass(frozen=True, slots=True)
class GroundedQAResult:
    question: str
    answer: str
    answer_status: str
    uncertainty_or_gaps: str | None
    retrieval_mode: RetrievalMode
    scoped_document_ids: tuple[str, ...]
    excluded_legacy_document_ids: tuple[str, ...]
    citations: tuple[VerifiedCitation, ...]
    quote_checks: tuple[VerifiedQuoteCheck, ...]
    claim_checks: tuple[ClaimVerification, ...]
    rejected_evidence_ids: tuple[str, ...]
    verification_passed: bool
    verification_limitations: str
    warnings: tuple[str, ...]
    llm_identity: LLMModelIdentity | None
    llm_usage: dict[str, Any] | None = None
    verification_summary: VerificationSummary | None = None
    # How many retrieved candidates were sent to the model, and why others were not.
    context: dict[str, Any] | None = None


def _usage_dict(provider: object) -> dict[str, Any] | None:
    """Token metadata the provider recorded for its last call (no prompts or document text)."""
    usage = getattr(provider, "last_usage", None)
    return usage.as_dict() if isinstance(usage, LLMUsage) else None


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def locate_quote(text: str, quote: str) -> tuple[int, int, str] | None:
    """Exact offsets of ``quote`` inside ``text``, tolerating only whitespace and typography.

    Typographic normalization maps single characters to single characters, so offsets found in
    the normalized text are offsets in the original text.
    """
    if not quote or not quote.strip():
        return None
    pos = text.find(quote)
    if pos >= 0:
        return pos, pos + len(quote), "exact_match"
    tokens = quote.split()
    pattern = r"\s+".join(re.escape(token) for token in tokens)
    match = re.search(pattern, text)
    if match:
        return match.start(), match.end(), "normalized_whitespace_match"
    typo_tokens = quote.translate(_TYPOGRAPHY).split()
    match = re.search(r"\s+".join(re.escape(token) for token in typo_tokens), text.translate(_TYPOGRAPHY))
    if match:
        return match.start(), match.end(), "normalized_typography_match"
    return None


def _check_quote(evidence_id: str, quote: str, evidence_by_id: dict[str, RetrievedEvidence]) -> VerifiedQuoteCheck:
    target = evidence_by_id.get(evidence_id)
    if target is None:
        return VerifiedQuoteCheck(evidence_id, quote, "invalid_evidence_id", False)
    if not quote or not quote.strip():
        return VerifiedQuoteCheck(evidence_id, quote, "empty_quote", False)
    located = locate_quote(target.text, quote)
    if located is None:
        return VerifiedQuoteCheck(evidence_id, quote, "unverified_not_found", False)
    start, end, status = located
    return VerifiedQuoteCheck(
        evidence_id, quote, status, True, char_start=target.char_start + start, char_end=target.char_start + end
    )


def _verify_quotes(
    raw: RawGroundedLLMResponse,
    evidence_by_id: dict[str, RetrievedEvidence],
) -> tuple[tuple[VerifiedQuoteCheck, ...], list[str]]:
    checks: list[VerifiedQuoteCheck] = []
    warnings: list[str] = []
    for item in raw.supporting_quotes:
        check = _check_quote(item.evidence_id, item.quote, evidence_by_id)
        checks.append(check)
        if check.status == "invalid_evidence_id":
            warnings.append(f"Supporting quote referenced unknown evidence ID '{item.evidence_id}'.")
        elif not check.verified:
            warnings.append(f"Quoted text for {item.evidence_id} was not found verbatim in that passage.")
    return tuple(checks), warnings


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _CLAIM_STOPWORDS and len(w) >= 3}


def _anchors(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_ANCHOR_RE.findall(text)))


def _has_negation(text: str) -> bool:
    lowered = text.lower()
    return any(token in _NEGATION_TOKENS for token in re.findall(r"[a-z/']+", lowered)) or "n't" in lowered


def _polarity_conflict(claim: str, quotes: Sequence[str]) -> bool:
    """True when a quote negates a key predicate that the claim states positively, or vice versa."""
    claim_negated = _has_negation(claim)
    claim_heads = {m.group(1).lower() for m in _HEAD_RE.finditer(claim)}
    if not claim_heads:
        return False
    for quote in quotes:
        negated_heads = {m.group(1).lower() for m in _NEGATED_HEAD_RE.finditer(quote)}
        if negated_heads & claim_heads and not claim_negated:
            return True
        quote_heads = {m.group(1).lower() for m in _HEAD_RE.finditer(quote)}
        if claim_negated and quote_heads & claim_heads and not _has_negation(quote):
            if {m.group(1).lower() for m in _NEGATED_HEAD_RE.finditer(claim)} & quote_heads:
                return True
    return False


def _anchor_value(anchor: str) -> Decimal | None:
    quantities = find_quantities(anchor)
    return quantities[0].value if len(quantities) == 1 else None


def _verify_structured_claims(
    claims: Sequence[RawClaim],
    evidence_by_id: dict[str, RetrievedEvidence],
) -> tuple[tuple[ClaimVerification, ...], list[str]]:
    results: list[ClaimVerification] = []
    warnings: list[str] = []
    all_text = "\n".join(ev.text for ev in evidence_by_id.values())
    evidence_texts = {eid: ev.text for eid, ev in evidence_by_id.items()}

    for claim in claims:
        ids = list(dict.fromkeys(ref.evidence_id for ref in claim.evidence))
        if claim.calculation is not None:
            ids += [op.evidence_id for op in claim.calculation.operands if op.evidence_id not in ids]
        invalid = [eid for eid in ids if eid not in evidence_by_id]
        valid = [eid for eid in ids if eid in evidence_by_id]
        quoted = [ref for ref in claim.evidence if ref.quote and ref.quote.strip()]
        checks = [_check_quote(ref.evidence_id, ref.quote, evidence_by_id) for ref in quoted]
        verified_quotes = [c.quote for c in checks if c.verified]
        own_text = "\n".join(evidence_by_id[eid].text for eid in valid)

        calc: CalculationCheck | None = None
        calc_values: set[Decimal] = set()
        if claim.calculation is not None:
            calc = verify_calculation(claim.calculation, evidence_texts)
            if calc.verified and calc.result_value is not None:
                calc_values.add(calc.result_value)

        scope_text = all_text if claim.claim_type in ("uncertainty", "missing_evidence") else own_text
        unmatched = tuple(
            anchor
            for anchor in _anchors(claim.text)
            if anchor not in scope_text and _anchor_value(anchor) not in calc_values
        )
        overlap = bool(verified_quotes) and bool(
            _content_words(claim.text) & _content_words(" ".join(verified_quotes))
            or set(_anchors(claim.text)) & set(_anchors(" ".join(verified_quotes)))
        )
        relevance = "overlap" if overlap else ("no_overlap" if verified_quotes else "not_applicable")

        status, detail = _classify_claim(claim, invalid, valid, checks, verified_quotes, unmatched, overlap, calc)
        supported = status in SUPPORTED_CLAIM_STATUSES
        if not supported:
            warnings.append(f"Claim not supported ({status.replace('_', ' ')}): {detail}")
        results.append(
            ClaimVerification(
                claim_text=claim.text,
                supported=supported,
                matched_evidence_ids=tuple(valid),
                unmatched_anchors=unmatched,
                warning=None if supported else detail,
                claim_type=claim.claim_type,
                status=status,
                evidence_ids=tuple(ids),
                quotes_verified=len(verified_quotes),
                quotes_total=len(checks),
                relevance=relevance,
                calculation=calc,
                detail=detail,
            )
        )
    return tuple(results), warnings


def _classify_claim(
    claim: RawClaim,
    invalid: list[str],
    valid: list[str],
    checks: list[VerifiedQuoteCheck],
    verified_quotes: list[str],
    unmatched: tuple[str, ...],
    overlap: bool,
    calc: CalculationCheck | None,
) -> tuple[str, str]:
    if invalid:
        return "invalid_evidence", f"cites evidence ID(s) {invalid} that were not supplied."
    failed = [c for c in checks if not c.verified]
    if failed:
        return "unsupported", f"quote for {failed[0].evidence_id} was not found in that passage."
    kind = claim.claim_type
    if kind == "documented_fact":
        if not verified_quotes:
            return "unsupported", "a documented fact needs a verbatim quote from its evidence."
        if unmatched:
            return "unsupported", f"value(s) {list(unmatched)} do not appear in the claim's own evidence."
        if not overlap:
            return "irrelevant_evidence", "the quote is authentic but shares no wording or values with the claim."
        if _polarity_conflict(claim.text, verified_quotes):
            return "polarity_conflict", "the claim and its quote disagree on negation (for example approved vs not approved)."
        return "quote_verified", "quote found verbatim at exact offsets; wording overlaps the claim."
    if kind == "derived_calculation":
        if calc is None:
            return "unsupported", "a derived number needs a declared calculation."
        if not calc.verified:
            return "calculation_failed", calc.detail
        if calc.result_value not in {_anchor_value(a) for a in _anchors(claim.text)}:
            return "unsupported", "the claim text does not state the verified result."
        if unmatched:
            return "unsupported", f"value(s) {list(unmatched)} are neither in the evidence nor the verified result."
        return "calculation_verified", calc.detail
    if kind == "inference":
        if not valid:
            return "unsupported", "an inference must reference the evidence it rests on."
        if unmatched:
            return "unsupported", f"value(s) {list(unmatched)} do not appear in the referenced evidence."
        return "inference_declared", "labelled inference; its reasoning is not automatically verifiable."
    if unmatched:
        return "unsupported", f"value(s) {list(unmatched)} do not appear in any supplied passage."
    return "gap_statement", "statement about missing or uncertain evidence."


def _verify_claims(
    answer: str,
    answer_status: str,
    cited_evidences: Sequence[tuple[str, RetrievedEvidence]],
) -> tuple[tuple[ClaimVerification, ...], list[str]]:
    if answer_status == "insufficient_evidence":
        return (), []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    if not sentences:
        return (), []

    claims: list[ClaimVerification] = []
    warnings: list[str] = []
    ev_lower = [(eid, ev.text.lower()) for eid, ev in cited_evidences]
    ev_raw = [(eid, ev.text) for eid, ev in cited_evidences]
    ev_words = {
        eid: {w for w in _WORD_RE.findall(txt) if w not in _CLAIM_STOPWORDS and len(w) >= 3}
        for eid, txt in ev_lower
    }

    for sentence in sentences:
        anchors = tuple(dict.fromkeys(_ANCHOR_RE.findall(sentence)))
        unmatched = tuple(
            anchor
            for anchor in anchors
            if not any(anchor in raw_txt for _, raw_txt in ev_raw)
        )

        claim_words = {
            w
            for w in _WORD_RE.findall(sentence.lower())
            if w not in _CLAIM_STOPWORDS and len(w) >= 3
        }
        matched_ids: list[str] = []
        for eid, words in ev_words.items():
            if not claim_words or len(claim_words & words) >= max(1, min(2, len(claim_words))):
                matched_ids.append(eid)

        # Check polarity / deferral caution: if cited evidence explicitly carries a
        # negation/deferral cue while the claim lacks negation or deferral phrasing.
        claim_lower = sentence.lower()
        polarity_warning: str | None = None
        evidence_has_negation = any(
            any(cue in txt for cue in _NEGATION_OR_DEFERRAL_CUES)
            for _, txt in ev_lower
        )
        claim_acknowledges_negation = any(
            token in claim_lower
            for token in (
                "no",
                "not",
                "never",
                "deferred",
                "unless",
                "only when",
                "n/a",
                "unavailable",
                "unapproved",
                "without",
                "cannot",
                "preliminary",
            )
        )
        if evidence_has_negation and not claim_acknowledges_negation:
            polarity_warning = (
                "Cited evidence contains negation, exception or deferral phrasing "
                "that may qualify this claim."
            )

        supported = bool(matched_ids) and not unmatched
        if unmatched:
            status = "anchor_not_found"
        elif not matched_ids:
            status = "heuristic_no_overlap"
        else:
            status = "heuristic_overlap"
        # A bare verdict ("No, not automatically.") restates the conclusion of the sentences
        # around it; it carries no value of its own to verify, so it is labelled an inference.
        is_verdict = not supported and not anchors and bool(_VERDICT_RE.match(sentence)) and len(claim_words) <= 3
        if is_verdict:
            status = "verdict"

        claims.append(
            ClaimVerification(
                claim_text=sentence,
                supported=supported or is_verdict,
                matched_evidence_ids=tuple(matched_ids),
                unmatched_anchors=unmatched,
                warning=polarity_warning,
                claim_type="inference" if is_verdict else "unclassified",
                status=status,
                evidence_ids=tuple(matched_ids),
                relevance="overlap" if matched_ids else "no_overlap",
                detail=(
                    "Bare yes/no verdict; labelled inference resting on the other sentences."
                    if is_verdict
                    else None
                ),
            )
        )

    # A verdict stands only if at least one substantive sentence is supported.
    if any(c.status == "verdict" for c in claims) and not any(c.status == "heuristic_overlap" for c in claims):
        claims = [
            ClaimVerification(**{**_claim_fields(c), "supported": False, "status": "heuristic_no_overlap"})
            if c.status == "verdict"
            else c
            for c in claims
        ]
    for claim in claims:
        if claim.unmatched_anchors:
            warnings.append(
                f"Answer claim contains anchor(s) {list(claim.unmatched_anchors)} not found in cited evidence."
            )
        if claim.status == "heuristic_no_overlap":
            warnings.append("An answer sentence had insufficient lexical overlap with cited evidence.")
        if claim.warning and claim.status != "verdict":
            warnings.append(claim.warning)

    return tuple(claims), warnings


def _claim_fields(claim: ClaimVerification) -> dict[str, Any]:
    return {name: getattr(claim, name) for name in ClaimVerification.__dataclass_fields__}


def _check_answer_prose(
    answer: str,
    cited_pairs: Sequence[tuple[str, RetrievedEvidence]],
    claim_checks: Sequence[ClaimVerification],
) -> ClaimVerification | None:
    """Numbers and codes in the free-text answer must still come from cited evidence or a verified calculation."""
    cited_text = "\n".join(ev.text for _, ev in cited_pairs)
    verified_results = {
        c.calculation.result_value
        for c in claim_checks
        if c.calculation is not None and c.calculation.verified and c.calculation.result_value is not None
    }
    unmatched = tuple(
        anchor
        for anchor in _anchors(answer)
        if anchor not in cited_text and _anchor_value(anchor) not in verified_results
    )
    if not unmatched:
        return None
    return ClaimVerification(
        claim_text=answer,
        supported=False,
        matched_evidence_ids=tuple(eid for eid, _ in cited_pairs),
        unmatched_anchors=unmatched,
        warning=f"Answer text states value(s) {list(unmatched)} found in no cited passage or verified calculation.",
        claim_type="unclassified",
        status="unsupported",
        relevance="not_assessed",
        detail=f"Answer text states value(s) {list(unmatched)} found in no cited passage or verified calculation.",
    )


def quote_check_dict(q: VerifiedQuoteCheck) -> dict[str, Any]:
    return {
        "evidence_id": q.evidence_id,
        "quote": q.quote,
        "status": q.status,
        "verified": q.verified,
        "char_start": q.char_start,
        "char_end": q.char_end,
    }


def calculation_dict(calc: CalculationCheck | None) -> dict[str, Any] | None:
    if calc is None:
        return None
    return {
        "operation": calc.operation,
        "status": calc.status,
        "verified": calc.verified,
        "declared_result": calc.declared_result,
        "computed_result": calc.computed_result,
        "result_unit": calc.result_unit,
        "detail": calc.detail,
        "operands": [
            {"value_text": o.value_text, "evidence_id": o.evidence_id, "status": o.status, "verified": o.verified}
            for o in calc.operand_checks
        ],
    }


def claim_check_dict(c: ClaimVerification) -> dict[str, Any]:
    """JSON form shared by the QA response and persisted investigation entries."""
    return {
        "claim_text": c.claim_text,
        "supported": c.supported,
        "matched_evidence_ids": list(c.matched_evidence_ids),
        "unmatched_anchors": list(c.unmatched_anchors),
        "warning": c.warning,
        "claim_type": c.claim_type,
        "status": c.status,
        "evidence_ids": list(c.evidence_ids),
        "quotes_verified": c.quotes_verified,
        "quotes_total": c.quotes_total,
        "relevance": c.relevance,
        "calculation": calculation_dict(c.calculation),
        "detail": c.detail,
    }


def build_verification_summary(
    method: str,
    rejected_ids: Sequence[str],
    quote_checks: Sequence[VerifiedQuoteCheck],
    claim_checks: Sequence[ClaimVerification],
) -> VerificationSummary:
    factual = [c for c in claim_checks if c.claim_type in _FACTUAL_TYPES]
    calcs = [c for c in claim_checks if c.calculation is not None]
    return VerificationSummary(
        method=method if claim_checks or quote_checks else "none",
        evidence_ids_valid=not rejected_ids and not any(c.status == "invalid_evidence" for c in claim_checks),
        rejected_evidence_ids=tuple(rejected_ids),
        quotes_verified=sum(1 for q in quote_checks if q.verified),
        quotes_total=len(quote_checks),
        quotes_with_exact_offsets=sum(1 for q in quote_checks if q.verified and q.char_start is not None),
        claims_total=len(claim_checks),
        claims_by_type=dict(Counter(c.claim_type for c in claim_checks)),
        factual_claims_supported=sum(1 for c in factual if c.supported),
        factual_claims_total=len(factual),
        calculations_verified=sum(1 for c in calcs if c.calculation is not None and c.calculation.verified),
        calculations_total=len(calcs),
        inferences=sum(1 for c in claim_checks if c.claim_type == "inference"),
        unsupported_claims=sum(1 for c in claim_checks if not c.supported),
        claim_statuses=dict(Counter(c.status for c in claim_checks)),
    )


def _to_citation(
    evidence_id: str, ev: RetrievedEvidence, quotes: tuple[VerifiedQuoteCheck, ...] = ()
) -> VerifiedCitation:
    return VerifiedCitation(
        evidence_id=evidence_id,
        chunk_id=ev.chunk_id,
        document_id=ev.document_id,
        filename=ev.filename,
        block_index=ev.block_index,
        char_start=ev.char_start,
        char_end=ev.char_end,
        locator=ev.locator,
        section=ev.section,
        content_type=ev.content_type,
        excerpt=ev.text,
        retrieval_channels=ev.retrieval_channels,
        lexical_score=ev.lexical_score,
        semantic_score=ev.semantic_score,
        rrf_score=ev.rrf_score,
        quotes=quotes,
    )


def answer_question(
    session: Session,
    question: str,
    *,
    document_ids: Sequence[str] | None = None,
    top_k: int | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    principal: Principal | None = None,
) -> GroundedQAResult:
    """Retrieve scoped evidence, generate grounded answer and verify citations/claims.

    ``principal`` limits retrieval (and therefore model context) to documents
    the caller may access.
    """
    resolved_emb = embedding_provider
    emb_config_warning: str | None = None
    if resolved_emb is None:
        try:
            resolved_emb = build_embedding_provider(settings)
        except Exception as exc:  # noqa: BLE001 - handled cleanly as lexical-only warning
            emb_config_warning = str(exc)

    context_limit = min(
        settings.llm_max_context_chunks,
        settings.retrieval_default_top_k if top_k is None else top_k,
    )
    retrieval = retrieve_evidence(
        session,
        question,
        document_ids=document_ids,
        top_k=context_limit,
        embedding_provider=resolved_emb,
        principal=principal,
    )
    # Retrieved evidence is plain data; end the read transaction so no database
    # lock is held while waiting for the model provider.
    session.rollback()
    selection = configured_context(retrieval.evidences, max_passages=context_limit)
    context_info = selection.as_dict()

    resolved_llm = llm_provider if llm_provider is not None else build_llm_provider(settings)
    if resolved_llm is None:
        raise LLMUnavailableError(
            "LLM provider is not configured. Set LLM_PROVIDER ('anthropic' or "
            "'openai_compatible'), LLM_MODEL and EVIDENCEDESK_LLM_API_KEY "
            "(a key is optional only for a local OpenAI-compatible endpoint)."
        )

    warnings = list(retrieval.warnings)
    if emb_config_warning and not any("Semantic retrieval" in w for w in warnings):
        warnings.append(
            f"Semantic retrieval unavailable ({emb_config_warning}); executed lexical-only BM25 retrieval."
        )

    if not retrieval.evidences:
        warnings.append(
            "No matching evidence passages were retrieved from the scoped documents."
        )
        return GroundedQAResult(
            question=question,
            answer="Insufficient evidence: no relevant passages were found in the selected documents.",
            answer_status="insufficient_evidence",
            uncertainty_or_gaps="No retrieved passages matched the question.",
            retrieval_mode=retrieval.mode,
            scoped_document_ids=retrieval.scoped_document_ids,
            excluded_legacy_document_ids=retrieval.excluded_legacy_document_ids,
            citations=(),
            quote_checks=(),
            claim_checks=(),
            rejected_evidence_ids=(),
            verification_passed=True,
            verification_limitations=VERIFICATION_LIMITATIONS,
            warnings=tuple(warnings),
            llm_identity=resolved_llm.identity,
            verification_summary=build_verification_summary("none", (), (), ()),
            context=context_info,
        )

    evidence_by_id: dict[str, RetrievedEvidence] = {}
    prompt_items: list[PromptEvidenceItem] = []
    for idx, ev in enumerate(selection.evidences, start=1):
        eid = f"E{idx}"
        evidence_by_id[eid] = ev
        prompt_items.append(
            PromptEvidenceItem(
                evidence_id=eid,
                document_id=ev.document_id,
                filename=ev.filename,
                location_label=ev.locator.describe(),
                section_label=(
                    " > ".join(ev.section.heading_path) if ev.section is not None else None
                ),
                text=ev.text,
            )
        )

    raw = resolved_llm.generate_grounded_answer(
        question=question,
        evidence_items=prompt_items,
    )
    warnings.extend(raw.warnings)

    valid_cited_ids: list[str] = []
    rejected_ids: list[str] = []
    for eid in raw.cited_evidence_ids:
        if eid in evidence_by_id:
            valid_cited_ids.append(eid)
        else:
            rejected_ids.append(eid)

    if rejected_ids:
        warnings.append(
            f"Model cited unsupported evidence ID(s) {rejected_ids}, which were rejected."
        )

    quote_checks, quote_warnings = _verify_quotes(raw, evidence_by_id)
    warnings.extend(quote_warnings)

    cited_pairs = [(eid, evidence_by_id[eid]) for eid in valid_cited_ids]
    if raw.claims:
        method = "structured_claims"
        claim_checks, claim_warnings = _verify_structured_claims(raw.claims, evidence_by_id)
        prose_check = _check_answer_prose(raw.answer, cited_pairs, claim_checks)
        if prose_check is not None:
            claim_checks = (*claim_checks, prose_check)
            claim_warnings.append(prose_check.detail or "")
    else:
        method = "sentence_heuristic"
        claim_checks, claim_warnings = _verify_claims(
            raw.answer,
            raw.answer_status,
            cited_pairs,
        )
    warnings.extend(claim_warnings)

    answer = raw.answer
    answer_status = raw.answer_status
    uncertainty = raw.uncertainty_or_gaps

    failed_quotes = any(not q.verified for q in quote_checks)
    failed_claims = any(not c.supported for c in claim_checks)

    # Fail closed if the model claimed an answer without any valid supplied citation.
    no_valid_citations_for_answer = (
        answer_status in ("answered", "partially_answered", "conflicting_evidence")
        and not valid_cited_ids
    )
    if no_valid_citations_for_answer:
        warnings.append(
            "Model produced no valid supplied evidence citations; downgraded status to insufficient_evidence."
        )
        answer_status = "insufficient_evidence"
        if uncertainty is None:
            uncertainty = "No valid citations backed the generated answer."

    verification_passed = not (
        rejected_ids
        or failed_quotes
        or failed_claims
        or no_valid_citations_for_answer
    )

    citations = tuple(
        _to_citation(eid, ev, tuple(q for q in quote_checks if q.evidence_id == eid and q.verified))
        for eid, ev in cited_pairs
    )
    # Deduplicate warnings preserving order.
    deduped_warnings = tuple(dict.fromkeys(warnings))
    summary = build_verification_summary(method, rejected_ids, quote_checks, claim_checks)

    return GroundedQAResult(
        question=question,
        answer=answer,
        answer_status=answer_status,
        uncertainty_or_gaps=uncertainty,
        retrieval_mode=retrieval.mode,
        scoped_document_ids=retrieval.scoped_document_ids,
        excluded_legacy_document_ids=retrieval.excluded_legacy_document_ids,
        citations=citations,
        quote_checks=quote_checks,
        claim_checks=claim_checks,
        rejected_evidence_ids=tuple(rejected_ids),
        verification_passed=verification_passed,
        verification_limitations=VERIFICATION_LIMITATIONS,
        warnings=deduped_warnings,
        llm_identity=resolved_llm.identity,
        llm_usage=_usage_dict(resolved_llm),
        verification_summary=summary,
        context=context_info,
    )
