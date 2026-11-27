"""Interval-only structural and Unicode extended grapheme segmentation.

Every function in this module operates on half-open code-point intervals
``[start, end)`` into an original ``block.text`` string and never constructs
modified or re-joined strings.

Unicode & Linguistic Notes
--------------------------
* Extended grapheme clusters use ``regex``'s ``\\X`` pattern (Unicode Standard
  Annex #29), preserving base + combining mark sequences, Indic virama/vowel
  conjuncts, regional-indicator flag pairs, emoji skin-tone modifiers, ZWJ
  sequences and ``\\r\\n`` as indivisible spans.
* Sentence segmentation is a **punctuation heuristic** (ASCII ``.!?``,
  Devanagari dandas ``।॥``, Arabic ``؟۔``, and CJK ``。！？``), not a linguistic
  sentence parser across all human languages or abbreviation conventions. It is
  used solely to prefer natural break positions when a paragraph exceeds
  ``max_tokens``; adjacent sentences that fit together remain a single untouched
  slice ``text[first.start:last.end]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import regex

_GRAPHEME_RE = regex.compile(r"\X")

# Two or more line breaks (LF or CRLF), optionally separated by spaces/tabs.
_PARAGRAPH_BREAK_RE = re.compile(r"(?:\r?\n[ \t]*){2,}")

# Punctuation heuristic:
# - Branch 1: space-delimited terminators (. ! ? । ॥ ؟ ۔) + optional closing
#   quotes/brackets, followed by required whitespace.
# - Branch 2: fullwidth / CJK terminators (。 ！ ？) + optional closing quotes/
#   brackets, followed by optional whitespace.
_SENTENCE_BOUNDARY_RE = re.compile(
    r"""(?:[.!?।॥؟۔]["'”’)\]\u00bb]*\s+|[。！？]["'”’)\]\u300d\u300f\uff09]*\s*)"""
)

_LINE_BREAK_RE = re.compile(r"\r?\n")
_WHITESPACE_RUN_RE = re.compile(r"\s+")
_WORD_START_RE = re.compile(r"(?<=\s)\S")


@dataclass(frozen=True, slots=True)
class Span:
    """Half-open ``[start, end)`` code-point interval into ``block.text``."""

    start: int
    end: int


def grapheme_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Partition ``text[start:end]`` into Unicode extended grapheme clusters."""
    resolved_end = len(text) if end is None else end
    if start >= resolved_end:
        return []
    return [
        Span(match.start(), match.end())
        for match in _GRAPHEME_RE.finditer(text, pos=start, endpos=resolved_end)
    ]


def grapheme_boundary_set(text: str, start: int = 0, end: int | None = None) -> set[int]:
    """Return all valid extended grapheme-cluster boundary offsets in ``[start, end]``."""
    resolved_end = len(text) if end is None else end
    boundaries = {start, resolved_end}
    for match in _GRAPHEME_RE.finditer(text, pos=start, endpos=resolved_end):
        boundaries.add(match.start())
        boundaries.add(match.end())
    return boundaries


def trim_span(
    text: str,
    start: int,
    end: int,
    *,
    grapheme_boundaries: set[int] | None = None,
) -> Span | None:
    """Trim outer pure-whitespace grapheme clusters without mutating ``text``.

    Fast-paths ordinary ASCII/Unicode whitespace when adjacent characters cannot
    form a combined grapheme cluster (e.g. a space followed by a combining mark
    ``" \\u0301"`` is NOT pure whitespace because ``" \\u0301".isspace()`` is
    ``False``). Returns ``None`` if ``text[start:end]`` contains only whitespace.
    """
    if start >= end:
        return None

    # Fast check: if edges are already non-whitespace and valid boundaries, keep as-is.
    if (
        not text[start].isspace()
        and not text[end - 1].isspace()
        and (
            grapheme_boundaries is None
            or (start in grapheme_boundaries and end in grapheme_boundaries)
        )
    ):
        return Span(start, end)

    # Walk leading graphemes until the first non-whitespace grapheme cluster.
    new_start: int | None = None
    for match in _GRAPHEME_RE.finditer(text, pos=start, endpos=end):
        if not match.group(0).isspace():
            new_start = match.start()
            break
    if new_start is None:
        return None

    # Walk trailing whitespace code points, then verify grapheme integrity at the tail.
    probe = end
    while probe > new_start and text[probe - 1].isspace():
        probe -= 1
    # Snap back to a genuine grapheme boundary when known, so finditer never
    # starts mid-cluster on multi-mark combining sequences.
    back_pos = max(new_start, probe - 1)
    if grapheme_boundaries is not None:
        while back_pos > new_start and back_pos not in grapheme_boundaries:
            back_pos -= 1
    new_end = new_start
    for match in _GRAPHEME_RE.finditer(text, pos=back_pos, endpos=end):
        if not match.group(0).isspace():
            new_end = match.end()

    return Span(new_start, new_end) if new_start < new_end else None


def _split_by_separator_regex(
    text: str,
    span: Span,
    pattern: re.Pattern[str],
    *,
    grapheme_boundaries: set[int],
) -> list[Span]:
    """Split ``span`` at ``pattern`` matches whose edges lie on grapheme boundaries."""
    parts: list[Span] = []
    cursor = span.start
    for match in pattern.finditer(text, span.start, span.end):
        sep_start, sep_end = match.start(), match.end()
        if sep_start not in grapheme_boundaries or sep_end not in grapheme_boundaries:
            continue
        trimmed = trim_span(
            text,
            cursor,
            sep_start,
            grapheme_boundaries=grapheme_boundaries,
        )
        if trimmed is not None:
            parts.append(trimmed)
        cursor = sep_end

    tail = trim_span(text, cursor, span.end, grapheme_boundaries=grapheme_boundaries)
    if tail is not None:
        parts.append(tail)
    return parts


def paragraph_spans(
    text: str,
    span: Span,
    *,
    grapheme_boundaries: set[int],
) -> list[Span]:
    """Split ``span`` into trimmed paragraph intervals."""
    return _split_by_separator_regex(
        text,
        span,
        _PARAGRAPH_BREAK_RE,
        grapheme_boundaries=grapheme_boundaries,
    )


def sentence_spans(
    text: str,
    span: Span,
    *,
    grapheme_boundaries: set[int],
) -> list[Span]:
    """Split a paragraph ``span`` into sentence intervals, keeping punctuation attached."""
    parts: list[Span] = []
    cursor = span.start
    for match in _SENTENCE_BOUNDARY_RE.finditer(text, span.start, span.end):
        next_start = match.end()
        if next_start >= span.end or next_start not in grapheme_boundaries:
            continue
        trimmed = trim_span(
            text,
            cursor,
            next_start,
            grapheme_boundaries=grapheme_boundaries,
        )
        if trimmed is not None:
            parts.append(trimmed)
        cursor = next_start

    tail = trim_span(text, cursor, span.end, grapheme_boundaries=grapheme_boundaries)
    if tail is not None:
        parts.append(tail)
    return parts


def line_spans(
    text: str,
    span: Span,
    *,
    grapheme_boundaries: set[int],
) -> list[Span]:
    """Split ``span`` on single ``\\n`` / ``\\r\\n`` line breaks."""
    return _split_by_separator_regex(
        text,
        span,
        _LINE_BREAK_RE,
        grapheme_boundaries=grapheme_boundaries,
    )


def word_spans(
    text: str,
    span: Span,
    *,
    grapheme_boundaries: set[int],
) -> list[Span]:
    """Split ``span`` on whitespace runs into non-whitespace word intervals."""
    return _split_by_separator_regex(
        text,
        span,
        _WHITESPACE_RUN_RE,
        grapheme_boundaries=grapheme_boundaries,
    )


def structural_and_word_starts(
    text: str,
    *,
    grapheme_boundaries: set[int],
) -> tuple[list[int], list[int]]:
    """Precompute sorted structural-start and word-start offsets for overlap snapping.

    Returns ``(structural_starts, word_starts)``, each sorted ascending and
    restricted to valid non-whitespace extended grapheme boundaries.
    """
    structural: set[int] = set()
    full = Span(0, len(text))
    for para in paragraph_spans(text, full, grapheme_boundaries=grapheme_boundaries):
        structural.add(para.start)
        for sent in sentence_spans(text, para, grapheme_boundaries=grapheme_boundaries):
            structural.add(sent.start)
    for match in _LINE_BREAK_RE.finditer(text):
        trimmed = trim_span(
            text,
            match.end(),
            len(text),
            grapheme_boundaries=grapheme_boundaries,
        )
        if trimmed is not None:
            structural.add(trimmed.start)

    words: list[int] = []
    first_trimmed = trim_span(text, 0, len(text), grapheme_boundaries=grapheme_boundaries)
    if first_trimmed is not None:
        words.append(first_trimmed.start)
    for match in _WORD_START_RE.finditer(text):
        pos = match.start()
        if pos in grapheme_boundaries and (not words or pos != words[-1]):
            words.append(pos)

    return sorted(structural), words
