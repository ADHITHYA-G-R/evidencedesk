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


class QACitationResponse(BaseModel):
    """Frontend-navigable citation tied to exact block & character span."""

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


class QAQuoteCheckResponse(BaseModel):
    """Verification outcome for a model-supplied verbatim quote."""

    evidence_id: str
    quote: str
    status: str
    verified: bool
    char_start: int | None = None
    char_end: int | None = None


class QAClaimCheckResponse(BaseModel):
    """Heuristic anchor & polarity check for an answer sentence."""

    claim_text: str
    supported: bool
    matched_evidence_ids: list[str]
    unmatched_anchors: list[str]
    warning: str | None = None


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
    warnings: list[str] = Field(default_factory=list)
    llm_model: QALLMModelInfo | None = None
