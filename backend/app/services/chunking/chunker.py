"""Span-first hybrid universal document chunking engine.

Algorithm Summary
-----------------
Each ``ExtractedBlock`` with ``block.has_text == True`` is chunked independently
(empty and whitespace-only blocks remain accounted for via ``total_blocks`` and
produce zero chunks):

1. **Hierarchical interval decomposition:** ``block.text`` is decomposed into
   ordered, disjoint ``_SpanUnit`` intervals preferring paragraphs -> sentences
   -> single-newline lines -> whitespace-delimited words. Any whitespace-free
   run that still exceeds ``max_tokens`` is marked ``oversized=True`` and
   subdivided strictly along Unicode extended grapheme-cluster (``\\X``)
   boundaries.
2. **Greedy packing & source-interval overlap:** Units are packed as exact
   ``block.text[char_start:char_end]`` slices without ``tokenizer.decode()`` or
   synthetic separator strings. Same-block overlap backtracks across preceding
   structural, word, or grapheme boundaries inside ``(prev_start, prev_end)`` so
   that ``shared = block.text[ov_start:prev_end]`` stays within
   ``overlap_tokens`` *and* fits alongside required forward progress within
   ``max_tokens``.
3. **Exact verification:** Every candidate interval is validated with
   ``tokenizer.count(block.text[char_start:char_end])`` (never assumed monotonic
   or approximated), and ``verify_chunked_document`` checks exact slice
   authenticity and 100% non-whitespace character coverage before returning.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from app.services.chunking.errors import (
    ChunkingContractError,
    OversizedGraphemeError,
)
from app.services.chunking.model import (
    SPAN_HYBRID_CHUNKER_VERSION,
    ChunkedDocument,
    ChunkingConfig,
    ExtractedChunk,
    verify_chunked_document,
)
from app.services.chunking.spans import (
    Span,
    grapheme_boundary_set,
    grapheme_spans,
    line_spans,
    paragraph_spans,
    sentence_spans,
    structural_and_word_starts,
    trim_span,
    word_spans,
)
from app.services.extraction.model import ExtractedBlock, NormalizedDocument
from app.services.tokenization import (
    ByteTokenTokenizer,
    Tokenizer,
    get_default_tokenizer,
    resolve_tokenizer_id,
)

# Bounded lookahead for tokenizers whose count(prefix) can dip on a slightly
# longer boundary merge (e.g. completing a merged BPE subword).
_NON_MONOTONIC_LOOKAHEAD = 6


@dataclass(frozen=True, slots=True)
class _SpanUnit:
    start: int
    end: int
    oversized: bool


class _BlockTokenIndex:
    """Single-pass UTF-8 byte-to-token lookup used only to seed search bounds.

    Estimates are ``O(log T)`` and are *always* verified with an exact
    ``tokenizer.count(block_text[start:end])`` call before any boundary is used.
    """

    __slots__ = ("_char_byte_starts", "_token_byte_starts", "_token_byte_ends")

    def __init__(
        self,
        char_byte_starts: list[int],
        token_byte_starts: list[int],
        token_byte_ends: list[int],
    ) -> None:
        self._char_byte_starts = char_byte_starts
        self._token_byte_starts = token_byte_starts
        self._token_byte_ends = token_byte_ends

    @classmethod
    def build(cls, text: str, tokenizer: ByteTokenTokenizer) -> _BlockTokenIndex:
        try:
            utf8_bytes = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ChunkingContractError(
                "Source block text contains invalid UTF-8 surrogate code points."
            ) from exc

        raw_lengths = tokenizer.encode_token_byte_lengths(text)
        if not isinstance(raw_lengths, Sequence):
            raise ChunkingContractError(
                "ByteTokenTokenizer.encode_token_byte_lengths must return a sequence of ints."
            )

        char_byte_starts = [0] * (len(text) + 1)
        running_chars = 0
        for index, ch in enumerate(text):
            cp = ord(ch)
            running_chars += 1 if cp < 0x80 else 2 if cp < 0x800 else 3 if cp < 0x10000 else 4
            char_byte_starts[index + 1] = running_chars

        token_starts: list[int] = []
        token_ends: list[int] = []
        running_tokens = 0
        for length in raw_lengths:
            if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
                raise ChunkingContractError(
                    "ByteTokenTokenizer.encode_token_byte_lengths must return positive ints."
                )
            token_starts.append(running_tokens)
            running_tokens += length
            token_ends.append(running_tokens)

        if running_tokens != len(utf8_bytes) or running_chars != len(utf8_bytes):
            raise ChunkingContractError(
                "ByteTokenTokenizer byte lengths do not sum to len(text.encode('utf-8'))."
            )

        return cls(char_byte_starts, token_starts, token_ends)

    def approx_tokens(self, char_start: int, char_end: int) -> int:
        if char_start >= char_end:
            return 0
        byte_a = self._char_byte_starts[char_start]
        byte_b = self._char_byte_starts[char_end]
        first_tok = bisect_right(self._token_byte_ends, byte_a)
        end_tok = bisect_left(self._token_byte_starts, byte_b)
        return max(0, end_tok - first_tok)


def _checked_count(tokenizer: Tokenizer, substring: str) -> int:
    count = tokenizer.count(substring)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ChunkingContractError(
            f"Tokenizer.count must return an int (not bool), got {type(count).__name__}."
        )
    if substring and not substring.isspace() and count < 1:
        raise ChunkingContractError(
            f"Tokenizer.count returned {count} for non-whitespace text; expected >= 1."
        )
    if count < 0:
        raise ChunkingContractError(f"Tokenizer.count returned negative value {count}.")
    return count


def _fits_budget(
    text: str,
    span: Span,
    max_tokens: int,
    tokenizer: Tokenizer,
    token_index: _BlockTokenIndex | None,
) -> bool:
    """True when ``text[span.start:span.end]`` has ``<= max_tokens`` tokens.

    Skips an expensive full-span encode when ``token_index`` proves the interior
    token count far exceeds ``max_tokens`` (boundary BPE differences affect at
    most a handful of edge tokens).
    """
    if token_index is not None and token_index.approx_tokens(span.start, span.end) > max_tokens + 8:
        return False
    return _checked_count(tokenizer, text[span.start : span.end]) <= max_tokens


def _decompose_block(
    text: str,
    max_tokens: int,
    tokenizer: Tokenizer,
    token_index: _BlockTokenIndex | None,
    grapheme_boundaries: set[int],
) -> list[_SpanUnit]:
    """Decompose ``text`` into ordered ``_SpanUnit`` intervals covering all non-whitespace."""
    units: list[_SpanUnit] = []
    full = trim_span(text, 0, len(text), grapheme_boundaries=grapheme_boundaries)
    if full is None:
        return units

    paragraphs = paragraph_spans(text, full, grapheme_boundaries=grapheme_boundaries)
    for para in paragraphs:
        if _fits_budget(text, para, max_tokens, tokenizer, token_index):
            units.append(_SpanUnit(para.start, para.end, oversized=False))
            continue

        sentences = sentence_spans(text, para, grapheme_boundaries=grapheme_boundaries)
        for sent in sentences:
            if len(sentences) > 1 and _fits_budget(
                text, sent, max_tokens, tokenizer, token_index
            ):
                units.append(_SpanUnit(sent.start, sent.end, oversized=False))
                continue

            lines = line_spans(text, sent, grapheme_boundaries=grapheme_boundaries)
            for line in lines:
                if len(lines) > 1 and _fits_budget(
                    text, line, max_tokens, tokenizer, token_index
                ):
                    units.append(_SpanUnit(line.start, line.end, oversized=False))
                    continue

                words = word_spans(text, line, grapheme_boundaries=grapheme_boundaries)
                for word in words:
                    if len(words) > 1 and _fits_budget(
                        text, word, max_tokens, tokenizer, token_index
                    ):
                        units.append(_SpanUnit(word.start, word.end, oversized=False))
                    else:
                        units.append(_SpanUnit(word.start, word.end, oversized=True))

    return units


def _max_fitting_end_index(
    text: str,
    chunk_start: int,
    ends: Sequence[int],
    max_tokens: int,
    tokenizer: Tokenizer,
    token_index: _BlockTokenIndex | None,
) -> tuple[int, int] | None:
    """Return ``(best_idx, exact_token_count)`` in ``ends`` fitting ``max_tokens``.

    Uses ``token_index`` (when available) or upward galloping + binary search so
    long runs never trigger quadratic ``O(N^2)`` full-remainder encoding, while
    validating every accepted candidate with an exact ``tokenizer.count`` call
    and tolerating local non-monotonic BPE token counts.
    """
    if not ends:
        return None

    cache: dict[int, int] = {}

    def count_at(idx: int) -> int:
        cached = cache.get(idx)
        if cached is None:
            cached = _checked_count(tokenizer, text[chunk_start : ends[idx]])
            cache[idx] = cached
        return cached

    # Step 1: establish a verified lower bound lo (checking small lookahead in
    # case a non-monotonic tokenizer merges adjacent graphemes into fewer tokens).
    best_idx: int | None = None
    best_count = 0
    initial_limit = min(len(ends), 1 + _NON_MONOTONIC_LOOKAHEAD)
    for probe in range(initial_limit):
        c = count_at(probe)
        if c <= max_tokens:
            best_idx = probe
            best_count = c
            break
    if best_idx is None:
        return None

    lo = best_idx
    last = len(ends) - 1
    if lo == last:
        return best_idx, best_count

    # Step 2: bracket [lo, hi) around the transition.
    hi = len(ends)
    if token_index is not None:
        # Binary-search the O(log T) byte-token estimate first.
        est_lo, est_hi = lo, last
        est = lo
        while est_lo <= est_hi:
            mid = (est_lo + est_hi) // 2
            if token_index.approx_tokens(chunk_start, ends[mid]) <= max_tokens:
                est = mid
                est_lo = mid + 1
            else:
                est_hi = mid - 1

        c_est = count_at(est)
        if c_est <= max_tokens:
            if est >= best_idx:
                best_idx, best_count = est, c_est
            lo = est
            step = 1
            while lo + step < len(ends):
                cand = lo + step
                c_cand = count_at(cand)
                if c_cand <= max_tokens:
                    best_idx, best_count = cand, c_cand
                    lo = cand
                    step *= 2
                else:
                    hi = cand
                    break
        else:
            hi = est
            step = 1
            while hi - step > lo:
                cand = hi - step
                c_cand = count_at(cand)
                if c_cand <= max_tokens:
                    if cand >= best_idx:
                        best_idx, best_count = cand, c_cand
                    lo = cand
                    break
                hi = cand
                step *= 2
    else:
        step = 1
        while lo + step < len(ends):
            cand = lo + step
            c_cand = count_at(cand)
            if c_cand <= max_tokens:
                best_idx, best_count = cand, c_cand
                lo = cand
                step *= 2
            else:
                hi = cand
                break

    # Step 3: binary search inside (lo, hi).
    while hi - lo > 1:
        mid = (lo + hi) // 2
        c_mid = count_at(mid)
        if c_mid <= max_tokens:
            lo = mid
            if mid >= best_idx:
                best_idx, best_count = mid, c_mid
        else:
            hi = mid

    # Step 4: bounded right-edge nudge for non-monotonic BPE merge dips.
    nudge_limit = min(len(ends), best_idx + 1 + _NON_MONOTONIC_LOOKAHEAD)
    for probe in range(best_idx + 1, nudge_limit):
        c_probe = count_at(probe)
        if c_probe <= max_tokens:
            best_idx, best_count = probe, c_probe

    return best_idx, best_count


def _longest_valid_overlap_from_candidates(
    text: str,
    candidates: Sequence[int],
    *,
    prev_end: int,
    min_new_end: int,
    overlap_tokens: int,
    max_tokens: int,
    tokenizer: Tokenizer,
    token_index: _BlockTokenIndex | None,
) -> tuple[int, int] | None:
    """Return ``(ov_start, shared_token_count)`` for the earliest valid start in ``candidates``.

    ``candidates`` must be sorted ascending inside ``(prev_start, prev_end)``.
    Searches *right-to-left* (smallest suffix first) with galloping + binary
    search so even huge previous chunks only touch ``O(overlap)`` characters.
    """
    if not candidates:
        return None

    verdict_cache: dict[int, int | None] = {}

    def shared_if_valid(idx: int) -> int | None:
        if idx in verdict_cache:
            return verdict_cache[idx]
        start = candidates[idx]
        if token_index is not None:
            if token_index.approx_tokens(start, prev_end) > overlap_tokens + 8:
                verdict_cache[idx] = None
                return None
            if token_index.approx_tokens(start, min_new_end) > max_tokens + 8:
                verdict_cache[idx] = None
                return None
        shared = _checked_count(tokenizer, text[start:prev_end])
        if shared > overlap_tokens:
            verdict_cache[idx] = None
            return None
        combined = _checked_count(tokenizer, text[start:min_new_end])
        if combined > max_tokens:
            verdict_cache[idx] = None
            return None
        verdict_cache[idx] = shared
        return shared

    last = len(candidates) - 1
    best_idx: int | None = None
    best_shared = 0
    initial_floor = max(-1, last - 1 - _NON_MONOTONIC_LOOKAHEAD)
    for probe in range(last, initial_floor, -1):
        shared = shared_if_valid(probe)
        if shared is not None:
            best_idx = probe
            best_shared = shared
            break
    if best_idx is None:
        return None

    # Gallop leftward (toward smaller indices == longer overlap suffixes).
    hi_valid = best_idx
    lo_invalid = -1
    step = 1
    while hi_valid - step >= 0:
        cand = hi_valid - step
        shared = shared_if_valid(cand)
        if shared is not None:
            best_idx, best_shared = cand, shared
            hi_valid = cand
            step *= 2
        else:
            lo_invalid = cand
            break

    while hi_valid - lo_invalid > 1:
        mid = (lo_invalid + hi_valid) // 2
        shared = shared_if_valid(mid)
        if shared is not None:
            hi_valid = mid
            if mid <= best_idx:
                best_idx, best_shared = mid, shared
        else:
            lo_invalid = mid

    nudge_floor = max(-1, best_idx - 1 - _NON_MONOTONIC_LOOKAHEAD)
    for probe in range(best_idx - 1, nudge_floor, -1):
        shared = shared_if_valid(probe)
        if shared is not None:
            best_idx, best_shared = probe, shared

    return candidates[best_idx], best_shared


def _slice_interior(sorted_offsets: Sequence[int], low_exclusive: int, high_exclusive: int) -> list[int]:
    left = bisect_right(sorted_offsets, low_exclusive)
    right = bisect_left(sorted_offsets, high_exclusive)
    return list(sorted_offsets[left:right])


def _select_overlap_start(
    text: str,
    *,
    prev_start: int,
    prev_end: int,
    min_new_end: int,
    overlap_tokens: int,
    max_tokens: int,
    tokenizer: Tokenizer,
    token_index: _BlockTokenIndex | None,
    structural_starts: Sequence[int],
    word_starts: Sequence[int],
    grapheme_boundaries: set[int],
) -> int | None:
    """Choose a coherent source start ``ov_start`` in ``(prev_start, prev_end)``.

    Prefers sentence/paragraph/line boundaries, then word boundaries (when they
    capture at least half the target overlap or start at the earliest word after
    ``prev_start``), and falls back to extended grapheme-cluster boundaries for
    whitespace-free runs, CJK, Indic scripts, URLs and emoji sequences.
    """
    if overlap_tokens <= 0 or prev_end - prev_start <= 1:
        return None

    min_coherent_tokens = max(1, overlap_tokens // 2)

    struct_candidates = _slice_interior(structural_starts, prev_start, prev_end)
    if struct_candidates:
        picked = _longest_valid_overlap_from_candidates(
            text,
            struct_candidates,
            prev_end=prev_end,
            min_new_end=min_new_end,
            overlap_tokens=overlap_tokens,
            max_tokens=max_tokens,
            tokenizer=tokenizer,
            token_index=token_index,
        )
        if picked is not None and picked[1] >= min_coherent_tokens:
            return picked[0]

    word_candidates = _slice_interior(word_starts, prev_start, prev_end)
    if word_candidates:
        picked = _longest_valid_overlap_from_candidates(
            text,
            word_candidates,
            prev_end=prev_end,
            min_new_end=min_new_end,
            overlap_tokens=overlap_tokens,
            max_tokens=max_tokens,
            tokenizer=tokenizer,
            token_index=token_index,
        )
        if picked is not None and (
            picked[1] >= min_coherent_tokens or picked[0] == word_candidates[0]
        ):
            return picked[0]

    # Grapheme-cluster fallback: restrict scan window via token_index when
    # available so huge blocks never materialize tens of thousands of graphemes.
    scan_start = prev_start
    if token_index is not None:
        # Walk back by powers of two in char offsets until approx_tokens > overlap_tokens + 16.
        span_width = 64
        while prev_end - span_width > prev_start:
            probe = prev_end - span_width
            if token_index.approx_tokens(probe, prev_end) > overlap_tokens + 16:
                scan_start = probe
                break
            span_width *= 2
        # Snap scan_start left onto an exact extended grapheme-cluster boundary.
        while scan_start > prev_start and scan_start not in grapheme_boundaries:
            scan_start -= 1

    grapheme_candidates = [
        span.start
        for span in grapheme_spans(text, scan_start, prev_end)
        if span.start > prev_start and not text[span.start : span.end].isspace()
    ]
    picked = _longest_valid_overlap_from_candidates(
        text,
        grapheme_candidates,
        prev_end=prev_end,
        min_new_end=min_new_end,
        overlap_tokens=overlap_tokens,
        max_tokens=max_tokens,
        tokenizer=tokenizer,
        token_index=token_index,
    )
    return None if picked is None else picked[0]


def _chunk_single_block(
    block: ExtractedBlock,
    *,
    config: ChunkingConfig,
    tokenizer: Tokenizer,
    starting_chunk_index: int,
) -> tuple[list[ExtractedChunk], set[int]]:
    text = block.text
    token_index = (
        _BlockTokenIndex.build(text, tokenizer)
        if isinstance(tokenizer, ByteTokenTokenizer)
        else None
    )
    grapheme_boundaries = grapheme_boundary_set(text)
    units = _decompose_block(
        text,
        config.max_tokens,
        tokenizer,
        token_index,
        grapheme_boundaries,
    )
    if not units:
        return [], grapheme_boundaries

    structural_starts, word_starts = (
        structural_and_word_starts(text, grapheme_boundaries=grapheme_boundaries)
        if config.overlap_tokens > 0
        else ([], [])
    )

    emitted: list[ExtractedChunk] = []
    prev_span: tuple[int, int] | None = None
    unit_idx = 0
    n_units = len(units)

    def emit(char_start: int, char_end: int, token_count: int) -> None:
        nonlocal prev_span
        chunk_text = text[char_start:char_end]
        emitted.append(
            ExtractedChunk(
                chunk_index=starting_chunk_index + len(emitted),
                block_index=block.index,
                locator=block.locator,
                section=block.section,
                content_type=block.content_type,
                char_start=char_start,
                char_end=char_end,
                text=chunk_text,
                token_count=token_count,
            )
        )
        prev_span = (char_start, char_end)

    while unit_idx < n_units:
        unit = units[unit_idx]

        if not unit.oversized:
            # Find contiguous run of normal (<= max_tokens) units.
            run_end = unit_idx + 1
            while run_end < n_units and not units[run_end].oversized:
                run_end += 1

            chunk_start = unit.start
            if prev_span is not None and config.overlap_tokens > 0:
                ov_start = _select_overlap_start(
                    text,
                    prev_start=prev_span[0],
                    prev_end=prev_span[1],
                    min_new_end=unit.end,
                    overlap_tokens=config.overlap_tokens,
                    max_tokens=config.max_tokens,
                    tokenizer=tokenizer,
                    token_index=token_index,
                    structural_starts=structural_starts,
                    word_starts=word_starts,
                    grapheme_boundaries=grapheme_boundaries,
                )
                if ov_start is not None:
                    chunk_start = ov_start

            candidate_ends = [units[pos].end for pos in range(unit_idx, run_end)]
            fitted = _max_fitting_end_index(
                text,
                chunk_start,
                candidate_ends,
                config.max_tokens,
                tokenizer,
                token_index,
            )
            if fitted is None:
                # Defensive fallback without overlap if non-monotonic interaction occurred.
                chunk_start = unit.start
                fitted = _max_fitting_end_index(
                    text,
                    chunk_start,
                    candidate_ends,
                    config.max_tokens,
                    tokenizer,
                    token_index,
                )
                if fitted is None:
                    raise ChunkingContractError(
                        f"Unit [{unit.start}:{unit.end}] verified <= max_tokens "
                        "failed packing unexpectedly."
                    )

            rel_idx, token_count = fitted
            emit(chunk_start, candidate_ends[rel_idx], token_count)
            unit_idx += rel_idx + 1
            continue

        # Oversized whitespace-free unit: subdivide strictly along \X graphemes.
        g_spans = [
            span
            for span in grapheme_spans(text, unit.start, unit.end)
            if not text[span.start : span.end].isspace()
        ]
        g_idx = 0
        n_graphemes = len(g_spans)

        while g_idx < n_graphemes:
            first_g = g_spans[g_idx]
            remaining_g_ends = [g_spans[pos].end for pos in range(g_idx, n_graphemes)]

            # Verify at least one grapheme prefix from first_g.start fits max_tokens.
            min_fit = _max_fitting_end_index(
                text,
                first_g.start,
                remaining_g_ends[: 1 + _NON_MONOTONIC_LOOKAHEAD],
                config.max_tokens,
                tokenizer,
                token_index,
            )
            if min_fit is None:
                first_tokens = _checked_count(tokenizer, text[first_g.start : first_g.end])
                raise OversizedGraphemeError(
                    block_index=block.index,
                    char_start=first_g.start,
                    char_end=first_g.end,
                    token_count=first_tokens,
                    max_tokens=config.max_tokens,
                )

            # Use the smallest fitting prefix as min_new_end for overlap sizing.
            min_new_end = first_g.end
            if _checked_count(tokenizer, text[first_g.start : first_g.end]) > config.max_tokens:
                # Non-monotonic dip case: use the earliest prefix that actually fit.
                for probe in range(1, min(len(remaining_g_ends), 1 + _NON_MONOTONIC_LOOKAHEAD)):
                    if (
                        _checked_count(tokenizer, text[first_g.start : remaining_g_ends[probe]])
                        <= config.max_tokens
                    ):
                        min_new_end = remaining_g_ends[probe]
                        break

            chunk_start = first_g.start
            if prev_span is not None and config.overlap_tokens > 0:
                ov_start = _select_overlap_start(
                    text,
                    prev_start=prev_span[0],
                    prev_end=prev_span[1],
                    min_new_end=min_new_end,
                    overlap_tokens=config.overlap_tokens,
                    max_tokens=config.max_tokens,
                    tokenizer=tokenizer,
                    token_index=token_index,
                    structural_starts=structural_starts,
                    word_starts=word_starts,
                    grapheme_boundaries=grapheme_boundaries,
                )
                if ov_start is not None:
                    chunk_start = ov_start

            fitted = _max_fitting_end_index(
                text,
                chunk_start,
                remaining_g_ends,
                config.max_tokens,
                tokenizer,
                token_index,
            )
            if fitted is None:
                chunk_start = first_g.start
                fitted = _max_fitting_end_index(
                    text,
                    chunk_start,
                    remaining_g_ends,
                    config.max_tokens,
                    tokenizer,
                    token_index,
                )
                assert fitted is not None  # guaranteed by min_fit check above

            rel_g_idx, token_count = fitted
            chosen_end = remaining_g_ends[rel_g_idx]
            g_idx += rel_g_idx + 1

            # If we just finished the oversized unit with room to spare, greedily
            # pack following normal units onto this tail interval.
            extra_normal_packed = 0
            if g_idx >= n_graphemes and token_count < config.max_tokens:
                run_end = unit_idx + 1
                while run_end < n_units and not units[run_end].oversized:
                    run_end += 1
                if run_end > unit_idx + 1:
                    tail_ends = [chosen_end] + [
                        units[pos].end for pos in range(unit_idx + 1, run_end)
                    ]
                    tail_fit = _max_fitting_end_index(
                        text,
                        chunk_start,
                        tail_ends,
                        config.max_tokens,
                        tokenizer,
                        token_index,
                    )
                    if tail_fit is not None and tail_fit[0] > 0:
                        extra_normal_packed = tail_fit[0]
                        chosen_end = tail_ends[extra_normal_packed]
                        token_count = tail_fit[1]

            emit(chunk_start, chosen_end, token_count)
            if extra_normal_packed:
                unit_idx += extra_normal_packed

        unit_idx += 1

    return emitted, grapheme_boundaries


def chunk_document(
    document: NormalizedDocument,
    *,
    config: ChunkingConfig | None = None,
    tokenizer: Tokenizer | None = None,
) -> ChunkedDocument:
    """Chunk a ``NormalizedDocument`` into verified span-addressed evidence chunks.

    * Pure function of ``(document, config, tokenizer)``: no database, FastAPI,
      settings or filesystem coupling.
    * Each chunk belongs to one ``ExtractedBlock``; overlap never crosses blocks,
      even when two blocks share an equal ``SourceLocator``.
    * Empty and whitespace-only blocks produce zero chunks while ``total_blocks``
      preserves ``len(document.blocks)``.
    * Raises ``ChunkingError`` subclasses on invalid inputs or unchunkable
      oversized graphemes; never returns partial results.
    """
    if not isinstance(document, NormalizedDocument):
        raise TypeError(
            f"document must be a NormalizedDocument, got {type(document).__name__}."
        )
    resolved_config = ChunkingConfig() if config is None else config
    if not isinstance(resolved_config, ChunkingConfig):
        raise TypeError(
            f"config must be a ChunkingConfig or None, got {type(resolved_config).__name__}."
        )
    resolved_tokenizer = get_default_tokenizer() if tokenizer is None else tokenizer
    if not isinstance(resolved_tokenizer, Tokenizer):
        raise TypeError(
            "tokenizer must implement the Tokenizer protocol ('encode', 'decode', 'count')."
        )
    tokenizer_id = resolve_tokenizer_id(resolved_tokenizer)

    all_chunks: list[ExtractedChunk] = []
    boundaries_by_block: dict[int, set[int]] = {}
    for block in document.blocks:
        if not block.has_text:
            continue
        block_chunks, boundaries = _chunk_single_block(
            block,
            config=resolved_config,
            tokenizer=resolved_tokenizer,
            starting_chunk_index=len(all_chunks),
        )
        boundaries_by_block[block.index] = boundaries
        all_chunks.extend(block_chunks)

    chunked = ChunkedDocument(
        document_format=document.document_format,
        mime_type=document.mime_type,
        extractor=document.extractor,
        chunking_config=resolved_config,
        tokenizer_id=tokenizer_id,
        chunker_version=SPAN_HYBRID_CHUNKER_VERSION,
        total_blocks=len(document.blocks),
        chunks=tuple(all_chunks),
    )
    verify_chunked_document(
        chunked,
        document,
        tokenizer=resolved_tokenizer,
        _precomputed_boundaries=boundaries_by_block,
    )
    return chunked
