"""Schemas for investigations, findings, evidence snapshots and reports."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class InvestigationCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    document_ids: list[str] | None = Field(default=None, max_length=200)


class InvestigationUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=4000)
    document_ids: list[str] | None = Field(default=None, max_length=200)


class InvestigationQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(default=None, max_length=200)
    top_k: int | None = Field(default=None, ge=1, le=20)


class InvestigationAnalyzeRequest(BaseModel):
    document_ids: list[str] | None = Field(default=None, max_length=200)
    focus: str | None = Field(default=None, max_length=1000)


class FindingReviewRequest(BaseModel):
    review_status: Literal["open", "acknowledged", "dismissed"]
    review_note: str | None = Field(default=None, max_length=4000)


class EvidenceSnapshotResponse(BaseModel):
    """A citation exactly as it was when the answer or finding was produced."""

    id: str
    role: str
    evidence_label: str
    availability: Literal["current", "document_reprocessed", "document_deleted", "access_restricted"]
    redacted: bool
    document_id: str
    document_filename: str | None
    document_sha256: str | None
    document_format: str | None
    processing_signature: str | None
    chunk_id: str | None
    block_index: int | None
    char_start: int | None
    char_end: int | None
    locator: dict[str, Any] | None
    location_label: str | None
    section: dict[str, Any] | None
    content_type: str | None
    excerpt: str | None
    quote: str | None
    quote_status: str | None
    created_at: datetime


class InvestigationEntryResponse(BaseModel):
    id: str
    kind: Literal["question", "analysis"]
    question: str
    answer: str | None
    answer_status: str | None
    uncertainty: list[str]
    warnings: list[str]
    verification_passed: bool
    verification: dict[str, Any]
    coverage: dict[str, Any]
    retrieval_mode: str | None
    llm_provider: str | None
    llm_model: str | None
    scope_document_ids: list[str]
    citations: list[EvidenceSnapshotResponse]
    finding_ids: list[str]
    created_at: datetime


class FindingResponse(BaseModel):
    id: str
    investigation_id: str
    investigation_title: str | None = None
    entry_id: str
    title: str
    category: str
    severity: str
    finding_status: str
    explanation: str
    uncertainty: str
    recommended_action: str
    verification_passed: bool
    warnings: list[str]
    review_status: str
    review_note: str | None
    supporting_evidence: list[EvidenceSnapshotResponse]
    contradicting_evidence: list[EvidenceSnapshotResponse]
    # Exceptions, amendments, approvals or precedence text that qualifies the finding.
    qualifying_evidence: list[EvidenceSnapshotResponse] = Field(default_factory=list)
    # Relationship assessment and reclassification notes; empty for findings recorded earlier.
    assessment: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class ScopeDocumentResponse(BaseModel):
    document_id: str
    filename: str | None
    availability: str


class InvestigationSummaryResponse(BaseModel):
    id: str
    title: str
    description: str | None
    created_by_user_id: str | None
    scope_document_ids: list[str]
    entry_count: int
    finding_count: int
    open_finding_count: int
    created_at: datetime
    updated_at: datetime


class InvestigationListResponse(BaseModel):
    total: int
    investigations: list[InvestigationSummaryResponse]


class InvestigationDetailResponse(BaseModel):
    id: str
    title: str
    description: str | None
    created_by_user_id: str | None
    scope_documents: list[ScopeDocumentResponse]
    entries: list[InvestigationEntryResponse]
    findings: list[FindingResponse]
    created_at: datetime
    updated_at: datetime


class FindingListResponse(BaseModel):
    total: int
    findings: list[FindingResponse]


class InvestigationReportResponse(BaseModel):
    generated_at: datetime
    generated_by: str
    investigation: InvestigationDetailResponse
    finding_counts_by_severity: dict[str, int]
    finding_counts_by_status: dict[str, int]
    disclaimers: list[str]
