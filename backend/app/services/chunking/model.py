"""Immutable data structures for span-first universal document chunking.

Provenance & Offset Conventions
-------------------------------
* Every ``ExtractedChunk`` belongs to a single ``ExtractedBlock`` identified by
  ``block_index`` (0-based index into ``NormalizedDocument.blocks``).
* ``char_start`` and ``char_end`` are **0-based Python Unicode code-point**
  offsets forming a half-open interval ``[char_start, char_end)`` into
  ``document.blocks[block_index].text``.
* Core source-slice invariant enforced by ``chunk_document``:
  ``chunk.text == document.blocks[chunk.block_index].text[chunk.char_start:chunk.char_end]``.

Local vs Cross-Object Invariants
--------------------------------
Constructing ``ExtractedChunk`` or ``ChunkedDocument`` in isolation validates
only **local invariants** (field types, non-boolean integers, ``0 <= char_start
< char_end``, ``len(text) == char_end - char_start``, non-whitespace content,
``1 <= token_count <= max_tokens``, contiguous ``chunk_index``, monotonic span
progression within each block, and consistent per-block metadata).

Constructing ``ExtractedChunk`` alone **cannot** prove that ``text`` is an
authentic substring of a source block or that ``token_count`` was measured by a
specific tokenizer when the original ``NormalizedDocument`` and ``Tokenizer``
are unavailable. Those **cross-object invariants** (exact slice equality against
``document.blocks[block_index].text``, locator/section/content-type agreement,
complete non-whitespace character coverage of every non-empty block, zero chunks
on empty blocks, and exact ``tokenizer.count(chunk.text)``) are enforced by
``verify_chunked_document`` and guaranteed by ``chunk_document``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from app.services.chunking.errors import ChunkingContractError, InvalidChunkingConfigError
from app.services.chunking.spans import grapheme_boundary_set
from app.services.extraction.locators import SourceLocator
from app.services.extraction.model import (
    BlockContentType,
    DocumentFormat,
    ExtractorIdentity,
    NormalizedDocument,
    SectionInfo,
)
from app.services.tokenization import Tokenizer

SPAN_HYBRID_CHUNKER_VERSION = "1"

_MIME_TYPE_PATTERN = re.compile(
    r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$"
)


def _require_real_int(value: object, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Validated token-budget configuration for universal chunking.

    ``overlap_tokens`` is a *target* upper bound for shared trailing context
    within the same source block, never a license to exceed ``max_tokens``,
    cross block boundaries, or split Unicode grapheme clusters.
    """

    max_tokens: int = 500
    overlap_tokens: int = 75

    def __post_init__(self) -> None:
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise InvalidChunkingConfigError(
                f"ChunkingConfig.max_tokens must be an int (not bool), "
                f"got {type(self.max_tokens).__name__}."
            )
        if isinstance(self.overlap_tokens, bool) or not isinstance(self.overlap_tokens, int):
            raise InvalidChunkingConfigError(
                f"ChunkingConfig.overlap_tokens must be an int (not bool), "
                f"got {type(self.overlap_tokens).__name__}."
            )
        if self.max_tokens < 1:
            raise InvalidChunkingConfigError(
                f"ChunkingConfig.max_tokens must be >= 1, got {self.max_tokens}."
            )
        if self.overlap_tokens < 0:
            raise InvalidChunkingConfigError(
                f"ChunkingConfig.overlap_tokens must be >= 0, got {self.overlap_tokens}."
            )
        if self.overlap_tokens >= self.max_tokens:
            raise InvalidChunkingConfigError(
                f"ChunkingConfig.overlap_tokens ({self.overlap_tokens}) must be "
                f"< max_tokens ({self.max_tokens})."
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "max_tokens": self.max_tokens,
            "overlap_tokens": self.overlap_tokens,
        }


@dataclass(frozen=True, slots=True)
class ExtractedChunk:
    """One immutable, span-addressed evidence chunk within a single source block."""

    chunk_index: int
    block_index: int
    locator: SourceLocator
    content_type: BlockContentType
    char_start: int
    char_end: int
    text: str
    token_count: int
    section: SectionInfo | None = None

    def __post_init__(self) -> None:
        _require_real_int(self.chunk_index, "ExtractedChunk.chunk_index", minimum=0)
        _require_real_int(self.block_index, "ExtractedChunk.block_index", minimum=0)
        if not isinstance(self.locator, SourceLocator):
            raise TypeError("ExtractedChunk.locator must be a SourceLocator.")
        if not isinstance(self.content_type, BlockContentType):
            raise TypeError("ExtractedChunk.content_type must be a BlockContentType.")
        if self.section is not None and not isinstance(self.section, SectionInfo):
            raise TypeError("ExtractedChunk.section must be a SectionInfo or None.")
        _require_real_int(self.char_start, "ExtractedChunk.char_start", minimum=0)
        _require_real_int(
            self.char_end,
            "ExtractedChunk.char_end",
            minimum=self.char_start + 1,
        )
        if not isinstance(self.text, str):
            raise TypeError("ExtractedChunk.text must be a str.")
        expected_len = self.char_end - self.char_start
        if len(self.text) != expected_len:
            raise ValueError(
                f"ExtractedChunk.text length ({len(self.text)}) must equal "
                f"char_end - char_start ({expected_len})."
            )
        if not self.text.strip():
            raise ValueError("ExtractedChunk.text must contain non-whitespace content.")
        _require_real_int(self.token_count, "ExtractedChunk.token_count", minimum=1)

    @property
    def unit(self) -> str:
        """Structural unit name from the underlying ``SourceLocator``."""
        return self.locator.unit

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "block_index": self.block_index,
            "unit": self.unit,
            "locator": self.locator.to_dict(),
            "section": None if self.section is None else self.section.to_dict(),
            "content_type": self.content_type.value,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "token_count": self.token_count,
            "text": self.text,
        }


@dataclass(frozen=True, slots=True)
class ChunkedDocument:
    """Immutable result of chunking a ``NormalizedDocument``."""

    document_format: DocumentFormat
    mime_type: str
    extractor: ExtractorIdentity
    chunking_config: ChunkingConfig
    tokenizer_id: str
    chunker_version: str
    total_blocks: int
    chunks: tuple[ExtractedChunk, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.document_format, DocumentFormat):
            raise TypeError("ChunkedDocument.document_format must be a DocumentFormat.")
        if not isinstance(self.mime_type, str) or not _MIME_TYPE_PATTERN.match(self.mime_type):
            raise ValueError(
                "ChunkedDocument.mime_type must be a lowercase 'type/subtype' "
                "media type without parameters."
            )
        if not isinstance(self.extractor, ExtractorIdentity):
            raise TypeError("ChunkedDocument.extractor must be an ExtractorIdentity.")
        if not isinstance(self.chunking_config, ChunkingConfig):
            raise TypeError("ChunkedDocument.chunking_config must be a ChunkingConfig.")
        for label, value in (
            ("tokenizer_id", self.tokenizer_id),
            ("chunker_version", self.chunker_version),
        ):
            if not isinstance(value, str) or not value or value != value.strip():
                raise ValueError(
                    f"ChunkedDocument.{label} must be a non-empty string without "
                    "leading or trailing whitespace."
                )
        _require_real_int(self.total_blocks, "ChunkedDocument.total_blocks", minimum=0)

        chunk_tuple = _as_chunk_tuple(self.chunks)
        if self.total_blocks == 0 and chunk_tuple:
            raise ValueError("ChunkedDocument with total_blocks=0 cannot contain chunks.")

        previous: ExtractedChunk | None = None
        for position, chunk in enumerate(chunk_tuple):
            if chunk.chunk_index != position:
                raise ValueError(
                    f"Chunk indexes must be 0..n-1 in order; chunk at position "
                    f"{position} has chunk_index={chunk.chunk_index}."
                )
            if chunk.block_index >= self.total_blocks:
                raise ValueError(
                    f"Chunk {position} references block_index={chunk.block_index}, "
                    f"which is outside total_blocks={self.total_blocks}."
                )
            if chunk.token_count > self.chunking_config.max_tokens:
                raise ValueError(
                    f"Chunk {position} has token_count={chunk.token_count}, "
                    f"exceeding max_tokens={self.chunking_config.max_tokens}."
                )
            if previous is not None:
                if chunk.block_index < previous.block_index:
                    raise ValueError(
                        "Chunks must be ordered by non-decreasing block_index."
                    )
                if chunk.block_index == previous.block_index:
                    if (
                        chunk.char_start <= previous.char_start
                        or chunk.char_end <= previous.char_end
                    ):
                        raise ValueError(
                            f"Same-block chunks must progress strictly monotonically: "
                            f"[{previous.char_start}:{previous.char_end}] -> "
                            f"[{chunk.char_start}:{chunk.char_end}]."
                        )
                    if (
                        chunk.locator != previous.locator
                        or chunk.section != previous.section
                        or chunk.content_type is not previous.content_type
                    ):
                        raise ValueError(
                            f"Chunks targeting block {chunk.block_index} carry "
                            "inconsistent locator, section or content_type metadata."
                        )
            previous = chunk

        object.__setattr__(self, "chunks", chunk_tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_format": self.document_format.value,
            "mime_type": self.mime_type,
            "extractor": self.extractor.to_dict(),
            "chunking_config": self.chunking_config.to_dict(),
            "tokenizer_id": self.tokenizer_id,
            "chunker_version": self.chunker_version,
            "total_blocks": self.total_blocks,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }


def _as_chunk_tuple(chunks: Iterable[ExtractedChunk]) -> tuple[ExtractedChunk, ...]:
    if isinstance(chunks, (str, bytes)):
        raise TypeError("ChunkedDocument.chunks must be an iterable of ExtractedChunk.")
    try:
        result = tuple(chunks)
    except TypeError:
        raise TypeError(
            "ChunkedDocument.chunks must be an iterable of ExtractedChunk."
        ) from None
    for item in result:
        if not isinstance(item, ExtractedChunk):
            raise TypeError(
                "ChunkedDocument.chunks must contain only ExtractedChunk instances."
            )
    return result


def verify_chunked_document(
    chunked: ChunkedDocument,
    source: NormalizedDocument,
    *,
    tokenizer: Tokenizer | None = None,
    _precomputed_boundaries: dict[int, set[int]] | None = None,
) -> None:
    """Verify all cross-object provenance and coverage invariants against ``source``.

    Raises ``ChunkingContractError`` if any chunk deviates from an exact slice of
    its source block, drops non-whitespace source characters, emits chunks for an
    empty block, or disagrees with ``tokenizer.count(chunk.text)``.
    """
    if (
        chunked.document_format is not source.document_format
        or chunked.mime_type != source.mime_type
        or chunked.extractor != source.extractor
        or chunked.total_blocks != len(source.blocks)
    ):
        raise ChunkingContractError(
            "ChunkedDocument header metadata does not match the source NormalizedDocument."
        )

    chunks_by_block: dict[int, list[ExtractedChunk]] = {}
    boundaries_by_block: dict[int, set[int]] = (
        dict(_precomputed_boundaries) if _precomputed_boundaries is not None else {}
    )
    for chunk in chunked.chunks:
        block = source.blocks[chunk.block_index]
        if not block.has_text:
            raise ChunkingContractError(
                f"Chunk {chunk.chunk_index} was emitted for empty block {block.index}."
            )
        if chunk.char_end > len(block.text):
            raise ChunkingContractError(
                f"Chunk {chunk.chunk_index} char_end={chunk.char_end} exceeds "
                f"block {block.index} length {len(block.text)}."
            )
        if block.text[chunk.char_start : chunk.char_end] != chunk.text:
            raise ChunkingContractError(
                f"Chunk {chunk.chunk_index} text is not an exact slice of block {block.index}."
            )
        boundaries = boundaries_by_block.get(block.index)
        if boundaries is None:
            boundaries = grapheme_boundary_set(block.text)
            boundaries_by_block[block.index] = boundaries
        if chunk.char_start not in boundaries or chunk.char_end not in boundaries:
            raise ChunkingContractError(
                f"Chunk {chunk.chunk_index} [{chunk.char_start}:{chunk.char_end}] "
                f"splits an extended grapheme cluster in block {block.index}."
            )
        if (
            chunk.locator != block.locator
            or chunk.section != block.section
            or chunk.content_type is not block.content_type
        ):
            raise ChunkingContractError(
                f"Chunk {chunk.chunk_index} provenance metadata does not match block {block.index}."
            )
        if tokenizer is not None:
            actual_tokens = tokenizer.count(chunk.text)
            if actual_tokens != chunk.token_count:
                raise ChunkingContractError(
                    f"Chunk {chunk.chunk_index} recorded token_count={chunk.token_count}, "
                    f"but tokenizer.count(chunk.text) returned {actual_tokens}."
                )
        chunks_by_block.setdefault(chunk.block_index, []).append(chunk)

    # Verify complete non-whitespace code-point coverage on every non-empty block.
    for block in source.blocks:
        block_chunks = chunks_by_block.get(block.index, [])
        if not block.has_text:
            if block_chunks:
                raise ChunkingContractError(
                    f"Empty block {block.index} produced {len(block_chunks)} chunk(s)."
                )
            continue
        if not block_chunks:
            raise ChunkingContractError(
                f"Non-empty block {block.index} produced zero chunks."
            )
        # Walk non-whitespace positions linearly against sorted monotonic intervals.
        cursor = 0
        chunk_pos = 0
        text = block.text
        n_chunks = len(block_chunks)
        while cursor < len(text):
            if text[cursor].isspace():
                cursor += 1
                continue
            while chunk_pos < n_chunks and block_chunks[chunk_pos].char_end <= cursor:
                chunk_pos += 1
            if chunk_pos >= n_chunks or block_chunks[chunk_pos].char_start > cursor:
                raise ChunkingContractError(
                    f"Block {block.index} lost non-whitespace character at offset {cursor}."
                )
            cursor = block_chunks[chunk_pos].char_end
