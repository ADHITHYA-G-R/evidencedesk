"""Schemas for document management, extraction, processing, evidence and embedding endpoints."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.db.models.document import DocumentStatus


class PageExtractionResponse(BaseModel):
    """Text extraction result for a single page."""

    page_number: int = Field(..., ge=1)
    text: str
    has_text: bool


class DocumentExtractionResponse(BaseModel):
    """Structured response for PDF text extraction."""

    filename: str
    total_pages: int = Field(..., ge=0)
    pages: list[PageExtractionResponse]


class DocumentUploadResponse(BaseModel):
    """Metadata returned after a PDF is persisted via single-file POST /documents."""

    id: str
    filename: str
    storage_path: str
    sha256: str
    file_size_bytes: int = Field(..., ge=0)
    total_pages: int | None = Field(default=None, ge=0)
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


class DocumentSummaryResponse(BaseModel):
    """Public document metadata without internal filesystem storage paths."""

    id: str
    filename: str
    sha256: str
    file_size_bytes: int = Field(..., ge=0)
    total_pages: int | None = Field(default=None, ge=0)
    total_blocks: int | None = Field(default=None, ge=0)
    status: DocumentStatus
    provenance_status: str
    requires_reprocessing: bool
    document_format: str | None = None
    mime_type: str | None = None
    extractor_name: str | None = None
    extractor_version: str | None = None
    chunker_version: str | None = None
    provenance_version: str | None = None
    block_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    embedding_count: int = Field(default=0, ge=0)
    processing_error: str | None = None
    access_level: str = "restricted"
    department: str | None = None
    owner_user_id: str | None = None
    owner_username: str | None = None
    can_manage: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentAccessUpdateRequest(BaseModel):
    """Change who may see a document (owner or administrator only)."""

    access_level: Literal["organization", "department", "restricted"]
    department: str | None = Field(default=None, max_length=128)


class SupportedFormatResponse(BaseModel):
    extension: str
    label: str
    mime_type: str


class DocumentListResponse(BaseModel):
    """List of uploaded documents with indexing counts."""

    total: int = Field(..., ge=0)
    documents: list[DocumentSummaryResponse]


class BatchUploadFailureItem(BaseModel):
    """Details for one file rejected during batch upload."""

    filename: str
    detail: str


class BatchDocumentUploadResponse(BaseModel):
    """Result for multi-document upload."""

    uploaded: list[DocumentSummaryResponse]
    failed: list[BatchUploadFailureItem] = Field(default_factory=list)


class DocumentStatusResponse(BaseModel):
    """Current processing & provenance status for a document."""

    document_id: str
    filename: str
    status: DocumentStatus
    provenance_status: str
    requires_reprocessing: bool
    processing_error: str | None = None
    processing_started_at: datetime | None = None
    processing_lease_expires_at: datetime | None = None
    total_pages: int | None = Field(default=None, ge=0)
    total_blocks: int | None = Field(default=None, ge=0)
    block_count: int = Field(default=0, ge=0)
    chunk_count: int = Field(default=0, ge=0)
    embedding_count: int = Field(default=0, ge=0)
    updated_at: datetime


class DocumentProcessResponse(BaseModel):
    """Metadata returned after synchronous document processing."""

    document_id: str
    filename: str
    status: DocumentStatus
    total_pages: int | None = Field(default=None, ge=0)
    total_blocks: int = Field(default=0, ge=0)
    chunk_count: int = Field(..., ge=0)
    tokenizer_encoding: str
    chunk_max_tokens: int = Field(..., ge=1)
    chunk_overlap_tokens: int = Field(..., ge=0)
    document_format: str | None = None
    extractor_name: str | None = None
    extractor_version: str | None = None
    chunker_version: str | None = None
    provenance_version: str | None = None
    embedding_status: str = "unconfigured"
    embedded_chunk_count: int = Field(default=0, ge=0)
    embedding_error: str | None = None
    updated_at: datetime


class EvidenceBlockResponse(BaseModel):
    """Immutable extracted source block with structural locator and SHA-256 digest."""

    block_id: str
    block_index: int = Field(..., ge=0)
    unit: str
    locator_schema_version: int
    locator: dict[str, Any]
    section: dict[str, Any] | None = None
    content_type: str
    location_label: str | None = None
    has_text: bool
    text_sha256: str
    text: str


class EvidenceChunkResponse(BaseModel):
    """Persisted evidence chunk with exact block offsets and slice verification flag."""

    chunk_id: str
    chunk_index: int = Field(..., ge=0)
    source_block_id: str | None = None
    block_index: int | None = Field(default=None, ge=0)
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    page_number: int | None = Field(default=None, ge=1)
    locator: dict[str, Any] | None = None
    location_label: str | None = None
    section: dict[str, Any] | None = None
    content_type: str | None = None
    token_count: int = Field(..., ge=0)
    text: str
    provenance_verified: bool


class DocumentEvidenceResponse(BaseModel):
    """Full source evidence view (blocks + span-verified chunks) for frontend inspection."""

    document_id: str
    filename: str
    status: DocumentStatus
    provenance_status: str
    requires_reprocessing: bool
    document_format: str | None = None
    sha256: str | None = None
    blocks: list[EvidenceBlockResponse]
    chunks: list[EvidenceChunkResponse]


class DocumentEmbedResponse(BaseModel):
    """Result after generating semantic embeddings for a processed document."""

    document_id: str
    provider: str
    model_name: str
    model_version: str
    dimensions: int = Field(..., ge=1)
    embedded_chunk_count: int = Field(..., ge=0)


class DocumentDeleteResponse(BaseModel):
    """Confirmation after deleting a document and its indexed artifacts."""

    document_id: str
    deleted: bool
