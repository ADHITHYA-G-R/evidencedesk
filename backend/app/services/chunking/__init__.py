"""Span-first universal document chunking foundation.

Consumes ``NormalizedDocument`` values from ``app.services.extraction`` and emits
immutable ``ChunkedDocument`` / ``ExtractedChunk`` values where every chunk is a
verified contiguous slice ``block.text[char_start:char_end]`` of one source block.

Independent of FastAPI, SQLAlchemy, Alembic, application settings, API schemas,
storage and persistent processing orchestration, and not yet wired into the
production PDF processing pipeline.
"""

from app.services.chunking.chunker import chunk_document
from app.services.chunking.errors import (
    ChunkingContractError,
    ChunkingError,
    InvalidChunkingConfigError,
    OversizedGraphemeError,
)
from app.services.chunking.model import (
    SPAN_HYBRID_CHUNKER_VERSION,
    ChunkedDocument,
    ChunkingConfig,
    ExtractedChunk,
    verify_chunked_document,
)

__all__ = [
    "SPAN_HYBRID_CHUNKER_VERSION",
    "ChunkedDocument",
    "ChunkingConfig",
    "ChunkingContractError",
    "ChunkingError",
    "ExtractedChunk",
    "InvalidChunkingConfigError",
    "OversizedGraphemeError",
    "chunk_document",
    "verify_chunked_document",
]
