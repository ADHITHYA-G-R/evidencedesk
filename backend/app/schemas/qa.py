"""Schemas for grounded question answering."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class QuestionAnswerRequest(BaseModel):
    """Request payload for POST /qa."""

    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of processed document IDs to scope retrieval. "
            "Omit to search all eligible processed documents."
        ),
    )
    top_k: int | None = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class QAQuoteCheckResponse(BaseModel):
    """Verification outcome for a model-supplied verbatim quote."""

    evidence_id: str
    quote: str
    status: str
    verified: bool
    char_start: int | None = None
    char_end: int | None = None


class QACitationResponse(BaseModel):
    """Frontend-navigable citation tied to exact block & character span.

    ``excerpt`` is the whole retrieved passage; ``supporting_quotes`` are the verified quotes from
    it (with document-level offsets), which viewers should show first.
    """

    evidence_id: str
    chunk_id: str
    document_id: str
    filename: str
    block_index: int = Field(..., ge=0)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    location_label: str
    locator: dict[str, Any]
    section: dict[str, Any] | None = None
    content_type: str
    excerpt: str
    retrieval_channels: list[str]
    lexical_score: float | None = None
    semantic_score: float | None = None
    rrf_score: float
    supporting_quotes: list[QAQuoteCheckResponse] = Field(default_factory=list)


class QACalculationOperandResponse(BaseModel):
    value_text: str
    evidence_id: str
    status: str
    verified: bool


class QACalculationResponse(BaseModel):
    """Deterministic re-computation of a model-declared calculation (no expression evaluation)."""

    operation: str
    status: str
    verified: bool
    declared_result: str
    computed_result: str | None = None
    result_unit: str | None = None
    detail: str
    operands: list[QACalculationOperandResponse]


class QAClaimCheckResponse(BaseModel):
    """Per-claim verification. ``supported`` never means semantically entailed.

    ``status`` names what was established: quote_verified, calculation_verified,
    inference_declared, gap_statement, verdict or heuristic_overlap (supported) and
    unsupported, invalid_evidence, irrelevant_evidence, polarity_conflict, calculation_failed,
    anchor_not_found or heuristic_no_overlap (not supported).
    """

    claim_text: str
    supported: bool
    matched_evidence_ids: list[str]
    unmatched_anchors: list[str]
    warning: str | None = None
    claim_type: str = "unclassified"
    status: str = "heuristic_overlap"
    evidence_ids: list[str] = Field(default_factory=list)
    quotes_verified: int = 0
    quotes_total: int = 0
    relevance: str = "not_assessed"
    calculation: QACalculationResponse | None = None
    detail: str | None = None


class QAVerificationSummaryResponse(BaseModel):
    """Independent verification dimensions; ``semantic_entailment`` is always ``not_verified``."""

    method: str
    evidence_ids_valid: bool
    rejected_evidence_ids: list[str]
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
    semantic_entailment: str
    claim_statuses: dict[str, int]


class QAContextResponse(BaseModel):
    """How many retrieved candidates were sent to the model, and why the others were not."""

    strategy: str
    candidates: int
    selected: int
    selected_tokens: int
    candidate_tokens: int
    dropped: dict[str, int] = Field(default_factory=dict)


class QALLMModelInfo(BaseModel):
    provider: str
    model_name: str


class QuestionAnswerResponse(BaseModel):
    """Structured grounded answer with citations, verification and retrieval metadata."""

    question: str
    answer: str
    answer_status: str
    uncertainty_or_gaps: str | None = None
    retrieval_mode: str
    scoped_document_ids: list[str]
    excluded_legacy_document_ids: list[str] = Field(default_factory=list)
    citations: list[QACitationResponse]
    quote_checks: list[QAQuoteCheckResponse]
    claim_checks: list[QAClaimCheckResponse]
    rejected_evidence_ids: list[str] = Field(default_factory=list)
    verification_passed: bool
    verification_limitations: str
    verification_summary: QAVerificationSummaryResponse | None = None
    context: QAContextResponse | None = None
    warnings: list[str] = Field(default_factory=list)
    llm_model: QALLMModelInfo | None = None
