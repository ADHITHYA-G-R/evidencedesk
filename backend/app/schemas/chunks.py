"""Schemas for document text chunks."""

from pydantic import BaseModel, Field


class TextChunk(BaseModel):
    """A token-limited chunk of document text with provenance metadata."""

    chunk_index: int = Field(..., ge=0)
    source_filename: str
    page_number: int = Field(..., ge=1)
    token_count: int = Field(..., ge=0)
    text: str
