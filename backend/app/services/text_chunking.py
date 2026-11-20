"""Token-based hybrid document chunking with page-aware provenance."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.config import settings
from app.schemas.chunks import TextChunk
from app.services.pdf_extraction import PageExtraction
from app.services.tokenization import Tokenizer, get_default_tokenizer

_PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class _Unit:
    """Atomic text unit that fits within the configured chunk size.

    ``carries_overlap`` is True when this unit already contains the configured
    overlap against the previous unit (used for sliding token windows). Packing
    must not prepend an additional overlap prefix in that case.
    """

    text: str
    join_prefix: str
    carries_overlap: bool = False


def _split_paragraphs(text: str) -> list[str]:
    """Split text on blank lines while keeping paragraph body content."""
    return [part for part in _PARAGRAPH_SPLIT_RE.split(text) if part != ""]


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences; punctuation stays with each sentence."""
    return [part for part in _SENTENCE_SPLIT_RE.split(text) if part != ""]


def _split_tokens(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
) -> list[str]:
    """Split text into sliding token windows of at most ``max_tokens``.

    Consecutive windows advance by ``max_tokens - overlap_tokens`` so that each
    window after the first already includes the configured overlap. Example with
    max=500 and overlap=75:

    - window 1: tokens [0, 500)
    - window 2: tokens [425, 925)
    - window 3: tokens [850, 1350)
    """
    token_ids = tokenizer.encode(text)
    if not token_ids:
        return []

    if len(token_ids) <= max_tokens:
        return [tokenizer.decode(token_ids)]

    step = max_tokens - overlap_tokens
    pieces: list[str] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))
        pieces.append(tokenizer.decode(token_ids[start:end]))
        if end >= len(token_ids):
            break
        start += step

    return pieces


def _token_windows_as_units(
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
    first_join_prefix: str,
) -> list[_Unit]:
    """Create units from sliding token windows for one oversized segment."""
    pieces = _split_tokens(text, max_tokens, overlap_tokens, tokenizer)
    units: list[_Unit] = []
    for piece_index, piece in enumerate(pieces):
        units.append(
            _Unit(
                text=piece,
                join_prefix=first_join_prefix if piece_index == 0 else "",
                carries_overlap=piece_index > 0,
            )
        )
    return units


def _make_units(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
) -> list[_Unit]:
    """Expand page text into units via paragraph → sentence → token preference."""
    units: list[_Unit] = []

    for paragraph_index, paragraph in enumerate(_split_paragraphs(text)):
        paragraph_prefix = "" if paragraph_index == 0 else "\n\n"

        if tokenizer.count(paragraph) <= max_tokens:
            units.append(
                _Unit(
                    text=paragraph,
                    join_prefix=paragraph_prefix,
                    carries_overlap=False,
                )
            )
            continue

        sentences = _split_sentences(paragraph)
        if not sentences:
            units.extend(
                _token_windows_as_units(
                    paragraph,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    tokenizer=tokenizer,
                    first_join_prefix=paragraph_prefix,
                )
            )
            continue

        for sentence_index, sentence in enumerate(sentences):
            sentence_prefix = paragraph_prefix if sentence_index == 0 else " "
            if tokenizer.count(sentence) <= max_tokens:
                units.append(
                    _Unit(
                        text=sentence,
                        join_prefix=sentence_prefix,
                        carries_overlap=False,
                    )
                )
                continue

            units.extend(
                _token_windows_as_units(
                    sentence,
                    max_tokens=max_tokens,
                    overlap_tokens=overlap_tokens,
                    tokenizer=tokenizer,
                    first_join_prefix=sentence_prefix,
                )
            )

    return units


def _compose_units(units: Sequence[_Unit]) -> str:
    """Join units using their recorded separators."""
    if not units:
        return ""

    parts: list[str] = [units[0].text]
    for unit in units[1:]:
        parts.append(f"{unit.join_prefix}{unit.text}")
    return "".join(parts)


def _compose_chunk(prefix: str, units: Sequence[_Unit]) -> str:
    """Combine an optional overlap prefix with newly packed units."""
    body = _compose_units(units)
    if not prefix:
        return body
    if not units:
        return prefix
    return f"{prefix}{units[0].join_prefix}{body}"


def _take_last_tokens(text: str, token_count: int, tokenizer: Tokenizer) -> str:
    """Return the decoded suffix containing up to ``token_count`` tokens."""
    if token_count <= 0 or not text:
        return ""
    token_ids = tokenizer.encode(text)
    if not token_ids:
        return ""
    return tokenizer.decode(token_ids[-token_count:])


def _drop_leading_tokens(text: str, token_count: int, tokenizer: Tokenizer) -> str:
    """Remove the first ``token_count`` tokens from ``text``."""
    if token_count <= 0 or not text:
        return text
    token_ids = tokenizer.encode(text)
    if token_count >= len(token_ids):
        return ""
    return tokenizer.decode(token_ids[token_count:])


def _fit_overlap_prefix(
    prefix: str,
    first_unit: _Unit,
    max_tokens: int,
    tokenizer: Tokenizer,
) -> str:
    """Shrink overlap from the front until prefix + first unit fit in max_tokens."""
    while prefix:
        candidate = _compose_chunk(prefix, [first_unit])
        if tokenizer.count(candidate) <= max_tokens:
            return prefix
        prefix = _drop_leading_tokens(prefix, 1, tokenizer)
    return ""


def _pack_page_chunks(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: Tokenizer,
) -> list[str]:
    """Pack a single page into overlapping, token-limited chunk strings.

    Overlap is applied exactly once per boundary:

    - Ordinary units: packing prepends up to ``overlap_tokens`` from the previous
      chunk when they fit under ``max_tokens``.
    - Sliding token windows: consecutive windows already contain overlap, marked
      with ``carries_overlap=True``, so packing does not prepend again.
    """
    units = _make_units(text, max_tokens, overlap_tokens, tokenizer)
    if not units:
        return []

    chunks: list[str] = []
    index = 0
    previous_chunk: str | None = None

    while index < len(units):
        prefix = ""
        apply_packing_overlap = (
            previous_chunk is not None
            and overlap_tokens > 0
            and not units[index].carries_overlap
        )
        if apply_packing_overlap:
            prefix = _take_last_tokens(previous_chunk, overlap_tokens, tokenizer)
            prefix = _fit_overlap_prefix(
                prefix,
                units[index],
                max_tokens,
                tokenizer,
            )

        packed: list[_Unit] = []
        while index < len(units):
            # Sliding windows that already carry overlap are emitted alone when
            # they are the first unit in this chunk; additional non-overlapping
            # units may still be packed after a short final window.
            if packed and units[index].carries_overlap:
                break

            candidate_units = packed + [units[index]]
            candidate = _compose_chunk(prefix, candidate_units)
            if tokenizer.count(candidate) <= max_tokens:
                packed.append(units[index])
                index += 1
            else:
                break

        if not packed:
            # Unit sizing guarantees a single unit fits without a packing prefix.
            packed = [units[index]]
            index += 1
            prefix = ""

        chunk_text = _compose_chunk(prefix, packed)
        chunks.append(chunk_text)
        previous_chunk = chunk_text

    return chunks


def chunk_pages(
    pages: Sequence[PageExtraction],
    source_filename: str,
    *,
    max_tokens: int | None = None,
    overlap_tokens: int | None = None,
    tokenizer: Tokenizer | None = None,
) -> list[TextChunk]:
    """Chunk page-level extraction results into token-limited text chunks.

    Empty pages (no extractable text) produce no chunks. Overlap is applied
    only between consecutive chunks that share the same page.
    """
    resolved_max = settings.chunk_max_tokens if max_tokens is None else max_tokens
    resolved_overlap = (
        settings.chunk_overlap_tokens if overlap_tokens is None else overlap_tokens
    )
    resolved_tokenizer = tokenizer or get_default_tokenizer(
        settings.tokenizer_encoding
    )

    if resolved_max < 1:
        raise ValueError("max_tokens must be at least 1.")
    if resolved_overlap < 0:
        raise ValueError("overlap_tokens cannot be negative.")
    if resolved_overlap >= resolved_max:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")

    chunks: list[TextChunk] = []
    chunk_index = 0

    for page in pages:
        if not page.has_text or not page.text.strip():
            continue

        page_chunk_texts = _pack_page_chunks(
            page.text,
            resolved_max,
            resolved_overlap,
            resolved_tokenizer,
        )
        for chunk_text in page_chunk_texts:
            token_count = resolved_tokenizer.count(chunk_text)
            if token_count > resolved_max:
                raise RuntimeError(
                    "Chunking produced a chunk exceeding the configured maximum."
                )
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    source_filename=source_filename,
                    page_number=page.page_number,
                    token_count=token_count,
                    text=chunk_text,
                )
            )
            chunk_index += 1

    return chunks
