"""Schemas for document extraction endpoints."""

from pydantic import BaseModel, Field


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
