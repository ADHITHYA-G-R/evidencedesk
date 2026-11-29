"""End-to-end stress test for multi-chunk packing and overlap.

Generates a deterministic in-memory PDF with PyMuPDF, then runs the existing
extraction and chunking services. Does not modify production configuration.

Run from anywhere:

    python backend/scripts/stress_test_chunking.py
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pymupdf

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.schemas.chunks import TextChunk  # noqa: E402
from app.services.pdf_extraction import extract_text_from_pdf  # noqa: E402
from app.services.text_chunking import chunk_pages  # noqa: E402
from app.services.tokenization import Tokenizer, get_default_tokenizer  # noqa: E402

SOURCE_FILENAME = "stress_chunking_in_memory.pdf"
PAGE_TWO_MARKER = "PAGE_TWO_UNIQUE_MARKER_OMEGA"
CROSS_PAGE_GUARD = "ORBITAL_CROSS_PAGE_GUARD"
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class CheckResult:
    """One stress-test assertion outcome."""

    passed: bool
    label: str
    detail: str


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace for preservation diagnostics."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def build_page_one_source_text(tokenizer: Tokenizer, max_tokens: int) -> str:
    """Build deterministic page-1 content that forces multi-chunk splitting."""
    paragraphs: list[str] = [
        (
            "BOUNDARY_ALPHA_START On 12 March 2026, EvidenceDesk recorded "
            "invoice #INV-9001 for $12,345.67 (approx. €11,200) at path "
            "C:\\Evidence\\Case-42 with note R&D / QA — “source of truth”. "
            "BOUNDARY_ALPHA_END"
        )
    ]

    # Multiple short paragraphs that should pack greedily until the token limit.
    for index in range(1, 36):
        paragraphs.append(
            (
                f"PACK_PARA_{index:03d}_START Review note {index}: retain clause "
                f"{index} with value INR {1000 + index:,}.50, deadline "
                f"{10 + (index % 20)} April 2026, and reference ID R-{index:04d}. "
                f"PACK_PARA_{index:03d}_END"
            )
        )

    # One sentence with no internal .!? terminators that exceeds max_tokens.
    blocks = [f"tokenblock{i:04d}" for i in range(1, 700)]
    oversized_body = "-".join(blocks)
    oversized_sentence = (
        "BOUNDARY_GAMMA_START "
        f"{oversized_body} "
        "BOUNDARY_GAMMA_END."
    )
    while tokenizer.count(oversized_sentence) <= max_tokens:
        oversized_sentence = (
            "BOUNDARY_GAMMA_START "
            f"{oversized_body}-extra{tokenizer.count(oversized_sentence)} "
            "BOUNDARY_GAMMA_END."
        )
    paragraphs.append(oversized_sentence)

    # Trailing paragraphs ensure packing continues after the oversized sentence.
    for index in range(36, 48):
        paragraphs.append(
            (
                f"PACK_PARA_{index:03d}_START Trailing evidence line {index} cites "
                f"marker Z-{index} and amount £{index * 3}.25. "
                f"PACK_PARA_{index:03d}_END"
            )
        )

    paragraphs.append(
        (
            "BOUNDARY_DELTA_START Final page-one paragraph keeps punctuation "
            "intact: (ok), [ok], {ok}, 50% complete, and email ops@example.test. "
            "BOUNDARY_DELTA_END"
        )
    )
    return "\n\n".join(paragraphs)


def build_page_two_source_text() -> str:
    """Build a short second page used to detect cross-page overlap leakage."""
    return (
        f"{PAGE_TWO_MARKER}\n\n"
        "This second page must not inherit overlap from page one content. "
        f"Distinctive phrase: {CROSS_PAGE_GUARD}."
    )


def build_stress_pdf_bytes(page_one_text: str, page_two_text: str) -> bytes:
    """Create an in-memory multi-page PDF containing the stress content."""
    document = pymupdf.open()
    try:
        height = 2000.0
        page_one = None
        for _ in range(8):
            if page_one is not None:
                document.delete_page(0)
            page_one = document.new_page(width=595.0, height=height)
            rect = pymupdf.Rect(40.0, 40.0, 555.0, height - 40.0)
            residual = page_one.insert_textbox(
                rect,
                page_one_text,
                fontsize=8.0,
                fontname="helv",
                align=pymupdf.TEXT_ALIGN_LEFT,
            )
            if residual >= 0:
                break
            height += 1200.0
        else:
            raise RuntimeError(
                "Unable to fit page-one stress text into a PyMuPDF text box."
            )

        page_two = document.new_page(width=595.0, height=842.0)
        page_two.insert_textbox(
            pymupdf.Rect(40.0, 40.0, 555.0, 802.0),
            page_two_text,
            fontsize=11.0,
            fontname="helv",
            align=pymupdf.TEXT_ALIGN_LEFT,
        )
        return document.tobytes()
    finally:
        document.close()


def longest_token_prefix_overlap(
    previous_tokens: list[int],
    next_tokens: list[int],
    *,
    limit: int,
) -> int:
    """Return the largest n <= limit where prev[-n:] == next[:n]."""
    max_n = min(limit, len(previous_tokens), len(next_tokens))
    for size in range(max_n, -1, -1):
        if size == 0:
            return 0
        if previous_tokens[-size:] == next_tokens[:size]:
            return size
    return 0


def string_aligned_overlap_tokens(
    previous_text: str,
    next_text: str,
    tokenizer: Tokenizer,
    *,
    limit: int,
) -> int:
    """Measure overlap using decoded token suffixes that prefix the next text."""
    previous_tokens = tokenizer.encode(previous_text)
    max_n = min(limit, len(previous_tokens))
    for size in range(max_n, -1, -1):
        prefix = tokenizer.decode(previous_tokens[-size:]) if size else ""
        if next_text.startswith(prefix):
            return size
    return 0


def reconstruct_page_text(
    page_chunks: list[TextChunk],
    tokenizer: Tokenizer,
) -> str:
    """Rebuild page text by stripping intentional same-page overlap prefixes."""
    if not page_chunks:
        return ""

    reconstructed = page_chunks[0].text
    for previous, current in zip(page_chunks, page_chunks[1:], strict=False):
        overlap_n = string_aligned_overlap_tokens(
            previous.text,
            current.text,
            tokenizer,
            limit=settings.chunk_overlap_tokens,
        )
        prefix = (
            tokenizer.decode(tokenizer.encode(previous.text)[-overlap_n:])
            if overlap_n
            else ""
        )
        reconstructed += current.text[len(prefix) :]
    return reconstructed


def missing_source_fragments(source: str, reconstructed: str) -> list[str]:
    """Find significant source fragments absent from reconstructed chunk text."""
    joined_norm = normalize_whitespace(reconstructed)
    missing: list[str] = []
    for part in re.split(r"\n+", source):
        fragment = part.strip()
        if not fragment:
            continue
        if normalize_whitespace(fragment) not in joined_norm:
            missing.append(fragment)
    return missing


def print_separator(title: str | None = None) -> None:
    line = "=" * 88
    print(line)
    if title:
        print(title)
        print(line)


def main() -> int:
    """Run the stress test and print a full verification report."""
    tokenizer = get_default_tokenizer(settings.tokenizer_encoding)
    max_tokens = settings.chunk_max_tokens
    overlap_tokens = settings.chunk_overlap_tokens

    print_separator("EvidenceDesk chunking stress test")
    print(f"Configured max tokens     : {max_tokens}")
    print(f"Configured overlap tokens : {overlap_tokens}")
    print(f"Tokenizer encoding        : {settings.tokenizer_encoding}")
    print(f"Source filename label     : {SOURCE_FILENAME}")
    print()

    page_one_text = build_page_one_source_text(tokenizer, max_tokens)
    page_two_text = build_page_two_source_text()
    page_one_planned_tokens = tokenizer.count(page_one_text)
    print(f"Planned page-1 token count (pre-PDF): {page_one_planned_tokens}")
    if page_one_planned_tokens < (max_tokens * 2 + overlap_tokens):
        print(
            "FAIL: planned page-1 content is too short to reliably force "
            "three or more chunks."
        )
        return 1

    pdf_bytes = build_stress_pdf_bytes(page_one_text, page_two_text)
    extraction = extract_text_from_pdf(pdf_bytes)
    chunks = chunk_pages(extraction.pages, SOURCE_FILENAME, tokenizer=tokenizer)

    extracted_token_total = sum(
        tokenizer.count(page.text) for page in extraction.pages if page.text
    )
    page_one = next(page for page in extraction.pages if page.page_number == 1)
    page_two = next(page for page in extraction.pages if page.page_number == 2)
    page_one_chunks = [chunk for chunk in chunks if chunk.page_number == 1]
    page_two_chunks = [chunk for chunk in chunks if chunk.page_number == 2]

    print_separator("Extraction / chunking metrics")
    print(f"Total PDF pages              : {extraction.total_pages}")
    print(f"Total extracted tokens       : {extracted_token_total}")
    print(f"Generated chunk count        : {len(chunks)}")
    print(f"Page-1 extracted tokens      : {tokenizer.count(page_one.text)}")
    print(f"Page-1 chunk count           : {len(page_one_chunks)}")
    print(f"Page-2 chunk count           : {len(page_two_chunks)}")
    print()
    print("Token count of every chunk:")
    for chunk in chunks:
        print(
            f"  - chunk_index={chunk.chunk_index:>2} "
            f"page={chunk.page_number} "
            f"tokens={chunk.token_count}"
        )

    print()
    print("Actual overlap token counts between consecutive chunks:")
    print("(token-sequence boundary match, capped at configured overlap)")
    overlap_rows: list[tuple[int, int, int, int, int]] = []
    for previous, current in zip(chunks, chunks[1:], strict=False):
        prev_tokens = tokenizer.encode(previous.text)
        next_tokens = tokenizer.encode(current.text)
        same_page = previous.page_number == current.page_number
        token_overlap = longest_token_prefix_overlap(
            prev_tokens,
            next_tokens,
            limit=overlap_tokens,
        )
        string_overlap = string_aligned_overlap_tokens(
            previous.text,
            current.text,
            tokenizer,
            limit=overlap_tokens,
        )
        overlap_rows.append(
            (
                previous.chunk_index,
                current.chunk_index,
                previous.page_number,
                current.page_number,
                token_overlap,
            )
        )
        scope = "same-page" if same_page else "cross-page"
        print(
            f"  - chunks {previous.chunk_index}->{current.chunk_index} "
            f"({scope}, pages {previous.page_number}->{current.page_number}): "
            f"token_overlap={token_overlap}, "
            f"string_aligned_overlap={string_overlap}"
        )

    checks: list[CheckResult] = []

    checks.append(
        CheckResult(
            len(page_one_chunks) >= 3,
            "page_one_at_least_three_chunks",
            f"page-1 produced {len(page_one_chunks)} chunk(s); expected >= 3",
        )
    )

    oversized = [chunk for chunk in chunks if chunk.token_count > max_tokens]
    checks.append(
        CheckResult(
            not oversized,
            "all_chunks_within_max_tokens",
            (
                "all chunks within limit"
                if not oversized
                else "oversized chunk indexes: "
                + ", ".join(
                    f"{chunk.chunk_index}({chunk.token_count})" for chunk in oversized
                )
            ),
        )
    )

    empty_chunks = [chunk for chunk in chunks if not chunk.text.strip()]
    checks.append(
        CheckResult(
            not empty_chunks,
            "no_empty_chunks",
            (
                "no empty chunks"
                if not empty_chunks
                else f"empty chunk indexes: {[chunk.chunk_index for chunk in empty_chunks]}"
            ),
        )
    )

    expected_indexes = list(range(len(chunks)))
    actual_indexes = [chunk.chunk_index for chunk in chunks]
    checks.append(
        CheckResult(
            actual_indexes == expected_indexes,
            "sequential_chunk_indexes",
            f"indexes={actual_indexes}",
        )
    )

    valid_pages = {page.page_number for page in extraction.pages}
    bad_pages = sorted(
        {chunk.page_number for chunk in chunks if chunk.page_number not in valid_pages}
    )
    provenance_ok = (
        not bad_pages
        and all(chunk.source_filename == SOURCE_FILENAME for chunk in chunks)
        and all(chunk.page_number in (1, 2) for chunk in chunks)
        and bool(page_one_chunks)
        and bool(page_two_chunks)
    )
    checks.append(
        CheckResult(
            provenance_ok,
            "page_provenance_correct",
            (
                "filename and page numbers retained"
                if provenance_ok
                else f"bad_pages={bad_pages}"
            ),
        )
    )

    # Sliding token windows bake overlap into the next window, so consecutive
    # same-page chunks should generally share overlap tokens. The only expected
    # zero-overlap case is the hard cut into the first max-sized token window
    # after ordinary paragraph packing, where packing-stage overlap cannot fit.
    same_page_overlap_ok = True
    same_page_overlap_details: list[str] = []
    exact_overlap_pairs = 0
    for previous, current in zip(page_one_chunks, page_one_chunks[1:], strict=False):
        token_overlap = longest_token_prefix_overlap(
            tokenizer.encode(previous.text),
            tokenizer.encode(current.text),
            limit=overlap_tokens,
        )
        string_overlap = string_aligned_overlap_tokens(
            previous.text,
            current.text,
            tokenizer,
            limit=overlap_tokens,
        )
        measured = max(token_overlap, string_overlap)
        entering_first_full_token_window = (
            measured == 0
            and current.token_count == max_tokens
            and "tokenblock" in current.text
            and "tokenblock" not in previous.text
        )

        if measured == overlap_tokens:
            exact_overlap_pairs += 1
            pair_ok = True
            note = "exact_configured_overlap"
        elif measured > 0:
            pair_ok = True
            note = "partial_or_retained_overlap"
        elif entering_first_full_token_window:
            pair_ok = True
            note = "allowed_hard_cut_into_first_token_window"
        else:
            pair_ok = False
            note = "missing_same_page_overlap"

        if not pair_ok:
            same_page_overlap_ok = False
        same_page_overlap_details.append(
            f"{previous.chunk_index}->{current.chunk_index}: "
            f"token={token_overlap}, string_aligned={string_overlap}, {note}"
        )

    checks.append(
        CheckResult(
            same_page_overlap_ok
            and len(page_one_chunks) >= 2
            and exact_overlap_pairs >= 1,
            "same_page_overlap_applied",
            "; ".join(same_page_overlap_details)
            if same_page_overlap_details
            else "no same-page consecutive pair available",
        )
    )

    cross_page_pairs = [
        (previous, current, token_overlap)
        for (previous, current, token_overlap) in (
            (chunks[index], chunks[index + 1], overlap_rows[index][4])
            for index in range(len(overlap_rows))
        )
        if previous.page_number != current.page_number
    ]
    cross_page_ok = True
    cross_page_details: list[str] = []
    for previous, current, token_overlap in cross_page_pairs:
        string_overlap = string_aligned_overlap_tokens(
            previous.text,
            current.text,
            tokenizer,
            limit=overlap_tokens,
        )
        leaked = token_overlap > 0 or string_overlap > 0
        if leaked or PAGE_TWO_MARKER not in current.text:
            cross_page_ok = False
        # Also ensure page-two text does not start with a suffix of page one.
        page_one_tail = previous.text[-120:]
        if current.text.startswith(page_one_tail.strip()):
            cross_page_ok = False
        cross_page_details.append(
            f"{previous.chunk_index}->{current.chunk_index}: "
            f"token={token_overlap}, string_aligned={string_overlap}"
        )
    if not cross_page_pairs:
        cross_page_ok = False
        cross_page_details.append("no cross-page consecutive pair found")
    checks.append(
        CheckResult(
            cross_page_ok,
            "no_overlap_across_page_boundaries",
            "; ".join(cross_page_details),
        )
    )

    # Content markers that must survive extraction + chunking.
    marker_checks = {
        "BOUNDARY_ALPHA_START": any(
            "BOUNDARY_ALPHA_START" in chunk.text for chunk in page_one_chunks
        ),
        "BOUNDARY_GAMMA_START": any(
            "BOUNDARY_GAMMA_START" in chunk.text for chunk in page_one_chunks
        ),
        "BOUNDARY_DELTA_END": any(
            "BOUNDARY_DELTA_END" in chunk.text for chunk in page_one_chunks
        ),
        "invoice #INV-9001": any(
            "INV-9001" in chunk.text for chunk in page_one_chunks
        ),
        "$12,345.67": any("$12,345.67" in chunk.text for chunk in page_one_chunks),
        PAGE_TWO_MARKER: any(PAGE_TWO_MARKER in chunk.text for chunk in page_two_chunks),
        CROSS_PAGE_GUARD: any(
            CROSS_PAGE_GUARD in chunk.text for chunk in page_two_chunks
        ),
    }
    missing_markers = [name for name, present in marker_checks.items() if not present]
    checks.append(
        CheckResult(
            not missing_markers,
            "distinctive_markers_preserved",
            (
                "all distinctive markers present"
                if not missing_markers
                else f"missing markers: {missing_markers}"
            ),
        )
    )

    reconstructed_page_one = reconstruct_page_text(page_one_chunks, tokenizer)
    missing_page_one = missing_source_fragments(page_one.text, reconstructed_page_one)
    exact_match = reconstructed_page_one == page_one.text
    normalized_match = normalize_whitespace(
        reconstructed_page_one
    ) == normalize_whitespace(page_one.text)
    preservation_ok = exact_match or normalized_match or not missing_page_one
    if exact_match:
        preservation_detail = "exact reconstruction matches extracted page-1 text"
    elif normalized_match:
        preservation_detail = (
            "DIAGNOSTIC WARNING: matches after whitespace normalization only"
        )
    elif missing_page_one:
        preservation_detail = (
            "CONFIRMED GAP: missing fragments: "
            + "; ".join(repr(fragment[:120]) for fragment in missing_page_one[:5])
        )
        preservation_ok = False
    else:
        preservation_detail = (
            "DIAGNOSTIC WARNING: reconstruction differs, but no missing "
            "significant fragments were detected"
        )
    checks.append(
        CheckResult(
            preservation_ok and not missing_page_one,
            "extracted_text_represented_in_chunks",
            preservation_detail,
        )
    )

    # Oversized sentence should force token-level splitting somewhere in page 1.
    gamma_chunks = [
        chunk for chunk in page_one_chunks if "BOUNDARY_GAMMA_START" in chunk.text
        or "BOUNDARY_GAMMA_END" in chunk.text
        or "tokenblock" in chunk.text
    ]
    checks.append(
        CheckResult(
            len(gamma_chunks) >= 2,
            "oversized_sentence_split_across_chunks",
            f"tokenblock/gamma related chunks={len(gamma_chunks)}",
        )
    )

    print()
    print_separator("Integrity-check results")
    failures = 0
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        if not check.passed:
            failures += 1
        print(f"[{status}] {check.label}: {check.detail}")

    print()
    print("Missing source text:")
    if missing_page_one:
        for fragment in missing_page_one:
            print(f"  - {fragment!r}")
        failures += 0  # already counted via preservation check
    else:
        print("  - none detected for page 1 (after overlap-aware reconstruction)")

    page_two_reconstructed = reconstruct_page_text(page_two_chunks, tokenizer)
    missing_page_two = missing_source_fragments(page_two.text, page_two_reconstructed)
    if missing_page_two:
        print("  - page 2 missing fragments:")
        for fragment in missing_page_two:
            print(f"    - {fragment!r}")
        failures += 1
        print("[FAIL] page_two_text_preservation: missing fragments detected")
    else:
        print("  - none detected for page 2")

    print()
    print_separator("Overall")
    if failures:
        print(f"RESULT: FAIL ({failures} check(s) failed)")
        return 1

    print("RESULT: PASS")
    print(
        "Multi-chunk packing, token-limit enforcement, same-page overlap, "
        "cross-page isolation, provenance, and preservation checks succeeded."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
