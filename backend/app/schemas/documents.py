"""Schemas for document extraction and ingestion endpoints."""

from datetime import datetime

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
    """Metadata returned after a PDF is persisted."""

    id: str
    filename: str
    storage_path: str
    sha256: str
    file_size_bytes: int = Field(..., ge=0)
    total_pages: int | None = Field(default=None, ge=0)
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime


class DocumentProcessResponse(BaseModel):
    """Metadata returned after synchronous document processing."""

    document_id: str
    filename: str
    status: DocumentStatus
    total_pages: int | None = Field(default=None, ge=0)
    chunk_count: int = Field(..., ge=0)
    tokenizer_encoding: str
    chunk_max_tokens: int = Field(..., ge=1)
    chunk_overlap_tokens: int = Field(..., ge=0)
    updated_at: datetime
