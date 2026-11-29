"""Immutable data structures returned by the retrieval subsystem."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from app.services.extraction import BlockContentType, SectionInfo, SourceLocator


class RetrievalMode(str, Enum):
    """Explicit retrieval mode actually executed for a query."""

    HYBRID = "hybrid"
    LEXICAL_ONLY = "lexical_only"


@dataclass(frozen=True, slots=True)
class RetrievedEvidence:
    """One ranked evidence chunk with deserialized source provenance."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    block_index: int
    char_start: int
    char_end: int
    text: str
    token_count: int
    locator: SourceLocator
    section: SectionInfo | None
    content_type: BlockContentType
    retrieval_channels: tuple[str, ...]
    lexical_rank: int | None
    lexical_score: float | None
    semantic_rank: int | None
    semantic_score: float | None
    rrf_score: float


def evidence_tie_break_key(evidence: RetrievedEvidence) -> tuple[str, int, str, str]:
    """Total order for evidence with equal scores, derived from document content.

    Document and chunk IDs are random per ingestion, so they must not decide the
    order of tied results; the chunk ID only separates byte-identical duplicates.
    """
    return (evidence.filename, evidence.chunk_index, evidence.text, evidence.chunk_id)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Full output of a scoped retrieval query."""

    query: str
    mode: RetrievalMode
    scoped_document_ids: tuple[str, ...]
    excluded_legacy_document_ids: tuple[str, ...]
    evidences: tuple[RetrievedEvidence, ...]
    warnings: tuple[str, ...]
    embedding_provider: str | None = None
    embedding_model: str | None = None
