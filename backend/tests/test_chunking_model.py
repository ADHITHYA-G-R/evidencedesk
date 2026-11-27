"""Immutable universal chunking models: local vs cross-object invariants.

Pure Python tests with zero PDF parsing, database, FastAPI, settings or storage.
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from app.services.chunking import (
    SPAN_HYBRID_CHUNKER_VERSION,
    ChunkedDocument,
    ChunkingConfig,
    ChunkingContractError,
    ChunkingError,
    ExtractedChunk,
    InvalidChunkingConfigError,
    OversizedGraphemeError,
    verify_chunked_document,
)
from app.services.extraction import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
    PdfPageLocator,
    SectionInfo,
)
from app.services.tokenization import get_default_tokenizer

EXTRACTOR = ExtractorIdentity("unit-test-extractor", "1")


def _chunk(
    chunk_index: int = 0,
    block_index: int = 0,
    char_start: int = 0,
    text: str = "Hello",
    token_count: int = 1,
    page: int = 1,
    section: SectionInfo | None = None,
) -> ExtractedChunk:
    return ExtractedChunk(
        chunk_index=chunk_index,
        block_index=block_index,
        locator=PdfPageLocator(page),
        section=section,
        content_type=BlockContentType.TEXT,
        char_start=char_start,
        char_end=char_start + len(text),
        text=text,
        token_count=token_count,
    )


def _chunked_doc(chunks, **overrides) -> ChunkedDocument:  # type: ignore[no-untyped-def]
    values = {
        "document_format": DocumentFormat.PDF,
        "mime_type": "application/pdf",
        "extractor": EXTRACTOR,
        "chunking_config": ChunkingConfig(500, 75),
        "tokenizer_id": "tiktoken:cl100k_base",
        "chunker_version": SPAN_HYBRID_CHUNKER_VERSION,
        "total_blocks": 2,
        "chunks": chunks,
    }
    values.update(overrides)
    return ChunkedDocument(**values)


# --------------------------------------------------------------------------
# ChunkingConfig
# --------------------------------------------------------------------------


def test_chunking_config_defaults_immutability_and_serialization() -> None:
    config = ChunkingConfig()

    assert config.max_tokens == 500
    assert config.overlap_tokens == 75
    assert config.to_dict() == {"max_tokens": 500, "overlap_tokens": 75}
    with pytest.raises(FrozenInstanceError):
        config.max_tokens = 100  # type: ignore[misc]


def test_chunking_config_accepts_edge_valid_budgets() -> None:
    minimal = ChunkingConfig(max_tokens=1, overlap_tokens=0)
    high_overlap = ChunkingConfig(max_tokens=10, overlap_tokens=9)

    assert (minimal.max_tokens, minimal.overlap_tokens) == (1, 0)
    assert (high_overlap.max_tokens, high_overlap.overlap_tokens) == (10, 9)


@pytest.mark.parametrize(
    ("max_tokens", "overlap_tokens"),
    [
        (True, 0),
        (False, 0),
        (10, True),
        (10, False),
        ("500", 75),
        (500.0, 75),
        (500, "75"),
        (500, None),
        (0, 0),
        (-5, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_chunking_config_rejects_booleans_non_ints_and_invalid_ranges(
    max_tokens: object, overlap_tokens: object
) -> None:
    with pytest.raises(InvalidChunkingConfigError):
        ChunkingConfig(max_tokens=max_tokens, overlap_tokens=overlap_tokens)  # type: ignore[arg-type]


def test_invalid_chunking_config_error_is_both_chunking_error_and_value_error() -> None:
    assert issubclass(InvalidChunkingConfigError, ChunkingError)
    assert issubclass(InvalidChunkingConfigError, ValueError)


# --------------------------------------------------------------------------
# ExtractedChunk local invariants
# --------------------------------------------------------------------------


def test_extracted_chunk_preserves_fields_and_is_immutable() -> None:
    section = SectionInfo(("4. Payment", "4.2 Disputes"))
    chunk = _chunk(
        chunk_index=2,
        block_index=1,
        char_start=10,
        text="30 calendar days",
        token_count=3,
        page=5,
        section=section,
    )

    assert chunk.unit == "page"
    assert chunk.char_end == 26
    assert chunk.to_dict() == {
        "chunk_index": 2,
        "block_index": 1,
        "unit": "page",
        "locator": {"kind": "pdf.page", "page_number": 5},
        "section": {"heading_path": ["4. Payment", "4.2 Disputes"]},
        "content_type": "text",
        "char_start": 10,
        "char_end": 26,
        "token_count": 3,
        "text": "30 calendar days",
    }
    with pytest.raises(FrozenInstanceError):
        chunk.text = "tampered"  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_index": -1},
        {"block_index": -1},
        {"char_start": -1, "char_end": 4},
        {"char_start": 5, "char_end": 5, "text": ""},
        {"char_start": 5, "char_end": 3, "text": "ab"},
        {"char_start": 0, "char_end": 10, "text": "short"},  # len != char_end - char_start
        {"char_start": 0, "char_end": 3, "text": "   "},  # whitespace-only chunk forbidden
        {"token_count": 0},
        {"token_count": -2},
    ],
)
def test_extracted_chunk_rejects_invalid_local_coordinates_and_counts(
    kwargs: dict[str, object],
) -> None:
    base: dict[str, object] = {
        "chunk_index": 0,
        "block_index": 0,
        "locator": PdfPageLocator(1),
        "content_type": BlockContentType.TEXT,
        "char_start": 0,
        "char_end": 5,
        "text": "Hello",
        "token_count": 1,
    }
    base.update(kwargs)
    with pytest.raises(ValueError):
        ExtractedChunk(**base)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("chunk_index", True),
        ("block_index", False),
        ("char_start", True),
        ("char_end", True),
        ("token_count", True),
        ("locator", {"kind": "pdf.page", "page_number": 1}),
        ("content_type", "text"),
        ("section", ("Heading",)),
        ("text", b"Hello"),
    ],
)
def test_extracted_chunk_rejects_booleans_and_wrong_types(
    field_name: str, bad_value: object
) -> None:
    base: dict[str, object] = {
        "chunk_index": 0,
        "block_index": 0,
        "locator": PdfPageLocator(1),
        "content_type": BlockContentType.TEXT,
        "char_start": 0,
        "char_end": 5,
        "text": "Hello",
        "token_count": 1,
    }
    base[field_name] = bad_value
    with pytest.raises(TypeError):
        ExtractedChunk(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# ChunkedDocument local invariants
# --------------------------------------------------------------------------


def test_chunked_document_coerces_chunks_to_immutable_tuple_and_serializes() -> None:
    source_list = [_chunk(0, 0, 0, "Alpha", 1, page=1), _chunk(1, 1, 0, "Beta", 1, page=2)]
    doc = _chunked_doc(source_list)
    source_list.append(_chunk(2, 1, 4, "Gamma", 1, page=2))

    assert isinstance(doc.chunks, tuple)
    assert len(doc.chunks) == 2
    serialized = json.loads(json.dumps(doc.to_dict()))
    assert serialized["tokenizer_id"] == "tiktoken:cl100k_base"
    assert serialized["chunker_version"] == SPAN_HYBRID_CHUNKER_VERSION
    assert serialized["total_blocks"] == 2
    assert [c["chunk_index"] for c in serialized["chunks"]] == [0, 1]


def test_chunked_document_allows_zero_chunks_when_blocks_exist_or_empty() -> None:
    empty_blocks_doc = _chunked_doc([], total_blocks=3)
    zero_blocks_doc = _chunked_doc([], total_blocks=0)

    assert empty_blocks_doc.chunks == ()
    assert zero_blocks_doc.chunks == ()
    with pytest.raises(ValueError, match="total_blocks=0"):
        _chunked_doc([_chunk()], total_blocks=0)


def test_chunked_document_enforces_index_ordering_budget_and_monotonic_spans() -> None:
    # Non-contiguous chunk_index
    with pytest.raises(ValueError, match="Chunk indexes"):
        _chunked_doc([_chunk(chunk_index=1)])

    # Out-of-range block_index
    with pytest.raises(ValueError, match="outside total_blocks"):
        _chunked_doc([_chunk(block_index=2)], total_blocks=2)

    # Exceeds max_tokens
    with pytest.raises(ValueError, match="exceeding max_tokens"):
        _chunked_doc([_chunk(token_count=11)], chunking_config=ChunkingConfig(10, 2))

    # Decreasing block_index
    with pytest.raises(ValueError, match="non-decreasing block_index"):
        _chunked_doc([_chunk(0, 1, 0, "Alpha", page=2), _chunk(1, 0, 0, "Beta", page=1)])

    # Enclosed chunk on same block (char_start advances, char_end does not)
    with pytest.raises(ValueError, match="strictly monotonically"):
        _chunked_doc(
            [
                ExtractedChunk(0, 0, PdfPageLocator(1), BlockContentType.TEXT, 0, 10, "0123456789", 2),
                ExtractedChunk(1, 0, PdfPageLocator(1), BlockContentType.TEXT, 2, 10, "23456789", 2),
            ]
        )

    # Enclosing chunk on same block (char_start stays at 0, char_end grows)
    with pytest.raises(ValueError, match="strictly monotonically"):
        _chunked_doc(
            [
                ExtractedChunk(0, 0, PdfPageLocator(1), BlockContentType.TEXT, 0, 5, "01234", 1),
                ExtractedChunk(1, 0, PdfPageLocator(1), BlockContentType.TEXT, 0, 10, "0123456789", 2),
            ]
        )


# --------------------------------------------------------------------------
# Cross-object verification (requires NormalizedDocument + Tokenizer)
# --------------------------------------------------------------------------


def test_local_chunk_construction_does_not_prove_source_authenticity_until_verified() -> None:
    """ExtractedChunk validates length locally; verify_chunked_document catches fake text."""
    source = NormalizedDocument(
        document_format=DocumentFormat.PDF,
        mime_type="application/pdf",
        extractor=EXTRACTOR,
        blocks=(ExtractedBlock(0, "REAL!", PdfPageLocator(1)),),
    )
    forged = _chunked_doc(
        [_chunk(0, 0, 0, "FAKE!", token_count=2, page=1)],
        total_blocks=1,
    )

    with pytest.raises(ChunkingContractError, match="not an exact slice"):
        verify_chunked_document(forged, source)


def test_verify_chunked_document_detects_missing_coverage_token_mismatch_and_split_grapheme() -> None:
    tok = get_default_tokenizer("cl100k_base")
    source = NormalizedDocument(
        document_format=DocumentFormat.PDF,
        mime_type="application/pdf",
        extractor=EXTRACTOR,
        blocks=(ExtractedBlock(0, "Alpha Beta", PdfPageLocator(1)),),
    )

    # Missing "Beta" -> fails non-whitespace coverage check.
    partial = _chunked_doc(
        [_chunk(0, 0, 0, "Alpha", token_count=tok.count("Alpha"), page=1)],
        total_blocks=1,
    )
    with pytest.raises(ChunkingContractError, match="lost non-whitespace character"):
        verify_chunked_document(partial, source, tokenizer=tok)

    # Wrong token_count -> fails tokenizer verification.
    wrong_count = _chunked_doc(
        [_chunk(0, 0, 0, "Alpha Beta", token_count=99, page=1)],
        total_blocks=1,
    )
    with pytest.raises(ChunkingContractError, match="tokenizer.count"):
        verify_chunked_document(wrong_count, source, tokenizer=tok)

    # Splitting a decomposed grapheme "e\u0301" at index 1 -> fails grapheme check.
    nfd_source = NormalizedDocument(
        document_format=DocumentFormat.PDF,
        mime_type="application/pdf",
        extractor=EXTRACTOR,
        blocks=(ExtractedBlock(0, "e\u0301x", PdfPageLocator(1)),),
    )
    split_grapheme = _chunked_doc(
        [
            ExtractedChunk(0, 0, PdfPageLocator(1), BlockContentType.TEXT, 0, 1, "e", 1),
            ExtractedChunk(1, 0, PdfPageLocator(1), BlockContentType.TEXT, 1, 3, "\u0301x", 2),
        ],
        total_blocks=1,
    )
    with pytest.raises(ChunkingContractError, match="splits an extended grapheme cluster"):
        verify_chunked_document(split_grapheme, nfd_source)


def test_oversized_grapheme_error_exposes_coordinates_without_leaking_text() -> None:
    err = OversizedGraphemeError(
        block_index=2,
        char_start=14,
        char_end=21,
        token_count=18,
        max_tokens=10,
    )
    assert (err.block_index, err.char_start, err.char_end, err.token_count, err.max_tokens) == (
        2,
        14,
        21,
        18,
        10,
    )
    assert "[14:21]" in str(err)
