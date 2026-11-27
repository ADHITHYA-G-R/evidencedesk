"""Schemas for system status and dashboard overview."""

from datetime import datetime

from pydantic import BaseModel


class ProviderStatus(BaseModel):
    configured: bool
    provider: str
    model: str | None = None
    endpoint_scope: str | None = None  # "local" | "remote" | None
    error: str | None = None


class FormatInfo(BaseModel):
    extension: str
    label: str


class EmbeddingCoverage(BaseModel):
    """How much of the searchable corpus has stored vectors for the configured model."""

    searchable_documents: int
    embedded_documents: int
    chunks_total: int
    chunks_embedded: int


class LLMModelOption(BaseModel):
    id: str
    display_name: str | None = None
    lifecycle: str | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    structured_outputs: bool | None = None
    selected: bool = False


class LLMModelListResponse(BaseModel):
    provider: str
    configured_model: str | None = None
    configured_model_available: bool | None = None
    models: list[LLMModelOption]


class SystemStatusResponse(BaseModel):
    app_name: str
    app_version: str
    database_ok: bool
    schema_revision: str | None
    authentication: str
    llm: ProviderStatus
    embeddings: ProviderStatus
    retrieval_mode: str
    embedding_coverage: EmbeddingCoverage | None = None
    supported_formats: list[FormatInfo]
    max_upload_bytes: int
    investigation_limits: dict[str, int]
    server_time: datetime


class RecentInvestigation(BaseModel):
    id: str
    title: str
    updated_at: datetime
    finding_count: int
    open_finding_count: int


class RecentFinding(BaseModel):
    id: str
    investigation_id: str
    investigation_title: str
    title: str
    severity: str
    finding_status: str
    review_status: str
    created_at: datetime


class OverviewResponse(BaseModel):
    documents_total: int
    documents_by_status: dict[str, int]
    documents_by_format: dict[str, int]
    documents_requiring_reprocessing: int
    investigations_total: int
    findings_total: int
    open_findings_by_severity: dict[str, int]
    recent_investigations: list[RecentInvestigation]
    recent_findings: list[RecentFinding]
