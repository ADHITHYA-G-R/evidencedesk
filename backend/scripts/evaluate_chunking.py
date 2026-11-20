"""Diagnose integrated PDF extraction + hybrid chunking on synthetic sample PDFs.

Run from anywhere:

    python backend/scripts/evaluate_chunking.py
"""

from __future__ import annotations

import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
SAMPLE_DOCUMENTS_DIR = PROJECT_ROOT / "sample_documents"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.schemas.chunks import TextChunk  # noqa: E402
from app.services.pdf_extraction import (  # noqa: E402
    ExtractionResult,
    PageExtraction,
    extract_text_from_pdf,
)
from app.services.text_chunking import chunk_pages  # noqa: E402
from app.services.tokenization import Tokenizer, get_default_tokenizer  # noqa: E402

SAMPLE_FILENAMES = [
    "01_supplier_framework_agreement.pdf",
    "02_employee_travel_policy.pdf",
    "03_finance_meeting_minutes.pdf",
    "04_data_centre_incident_report.pdf",
    "05_field_study_edge_cases.pdf",
]

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class CheckResult:
    """One integrity or diagnostic finding."""

    severity: str  # "FAIL" | "WARN" | "PASS"
    message: str


@dataclass
class DocumentEvaluation:
    """Aggregated evaluation for a single PDF."""

    filename: str
    extraction: ExtractionResult
    chunks: list[TextChunk]
    checks: list[CheckResult] = field(default_factory=list)
    preservation_notes: list[str] = field(default_factory=list)
    error: str | None = None


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace for preservation diagnostics."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def leading_overlap(previous: str, current: str, tokenizer: Tokenizer) -> str:
    """Longest token-suffix of ``previous`` that prefixes ``current``."""
    max_overlap = min(settings.chunk_overlap_tokens, tokenizer.count(previous))
    previous_tokens = tokenizer.encode(previous)
    for size in range(max_overlap, -1, -1):
        prefix = tokenizer.decode(previous_tokens[-size:]) if size else ""
        if current.startswith(prefix):
            return prefix
    return ""


def reconstruct_page_text(
    page_chunks: list[TextChunk],
    tokenizer: Tokenizer,
) -> str:
    """Rebuild page text by removing intentional same-page overlap prefixes."""
    if not page_chunks:
        return ""

    reconstructed = page_chunks[0].text
    for previous, current in zip(page_chunks, page_chunks[1:], strict=False):
        overlap = leading_overlap(previous.text, current.text, tokenizer)
        reconstructed += current.text[len(overlap) :]
    return reconstructed


def significant_fragments(text: str) -> list[str]:
    """Split page text into non-empty line/paragraph fragments for diagnostics."""
    fragments: list[str] = []
    for part in re.split(r"\n+", text):
        cleaned = part.strip()
        if cleaned:
            fragments.append(cleaned)
    return fragments


def diagnose_text_preservation(
    page: PageExtraction,
    page_chunks: list[TextChunk],
    tokenizer: Tokenizer,
) -> list[str]:
    """Compare source page text with chunks; distinguish warnings from gaps."""
    notes: list[str] = []
    if not page.has_text or not page.text.strip():
        if page_chunks:
            notes.append(
                f"CONFIRMED GAP: empty page {page.page_number} produced "
                f"{len(page_chunks)} chunk(s)."
            )
        return notes

    if not page_chunks:
        notes.append(
            f"CONFIRMED GAP: page {page.page_number} has extractable text but "
            "produced no chunks."
        )
        return notes

    reconstructed = reconstruct_page_text(page_chunks, tokenizer)
    source = page.text
    source_norm = normalize_whitespace(source)
    reconstructed_norm = normalize_whitespace(reconstructed)

    if reconstructed == source:
        notes.append(
            f"Page {page.page_number}: exact reconstruction matches source text."
        )
        return notes

    if reconstructed_norm == source_norm:
        notes.append(
            f"DIAGNOSTIC WARNING: page {page.page_number} matches after whitespace "
            "normalization (raw text differs; likely separator/overlap join effects)."
        )
        return notes

    joined_norm = normalize_whitespace(" ".join(chunk.text for chunk in page_chunks))
    missing_fragments = [
        fragment
        for fragment in significant_fragments(source)
        if normalize_whitespace(fragment) not in joined_norm
    ]

    if missing_fragments:
        preview = missing_fragments[:5]
        notes.append(
            f"CONFIRMED GAP: page {page.page_number} has "
            f"{len(missing_fragments)} source fragment(s) not found in chunk text. "
            f"Examples: {preview!r}"
        )
    else:
        notes.append(
            f"DIAGNOSTIC WARNING: page {page.page_number} raw/normalized "
            "reconstruction differs, but all significant source fragments appear "
            "somewhere in the page chunks (possible reordering/join artifacts)."
        )

    return notes


def run_integrity_checks(
    filename: str,
    extraction: ExtractionResult,
    chunks: list[TextChunk],
) -> list[CheckResult]:
    """Validate indexes, provenance, limits, and empty-page behaviour."""
    checks: list[CheckResult] = []
    max_tokens = settings.chunk_max_tokens

    expected_indexes = list(range(len(chunks)))
    actual_indexes = [chunk.chunk_index for chunk in chunks]
    if actual_indexes == expected_indexes:
        checks.append(
            CheckResult("PASS", "Chunk indexes are sequential and start at zero.")
        )
    else:
        checks.append(
            CheckResult(
                "FAIL",
                f"Chunk indexes are not sequential from zero: {actual_indexes}",
            )
        )

    valid_pages = {page.page_number for page in extraction.pages}
    invalid_page_refs = sorted(
        {
            chunk.page_number
            for chunk in chunks
            if chunk.page_number not in valid_pages
        }
    )
    if not invalid_page_refs:
        checks.append(
            CheckResult("PASS", "All chunk page numbers exist in the source PDF.")
        )
    else:
        checks.append(
            CheckResult(
                "FAIL",
                f"Chunks reference unknown page numbers: {invalid_page_refs}",
            )
        )

    oversized = [chunk for chunk in chunks if chunk.token_count > max_tokens]
    if not oversized:
        checks.append(
            CheckResult(
                "PASS",
                f"No chunk exceeds the configured maximum of {max_tokens} tokens.",
            )
        )
    else:
        details = ", ".join(
            f"#{chunk.chunk_index}({chunk.token_count})" for chunk in oversized
        )
        checks.append(
            CheckResult(
                "FAIL",
                f"{len(oversized)} chunk(s) exceed {max_tokens} tokens: {details}",
            )
        )

    empty_pages = {
        page.page_number
        for page in extraction.pages
        if (not page.has_text) or (not page.text.strip())
    }
    chunks_on_empty_pages = [
        chunk for chunk in chunks if chunk.page_number in empty_pages
    ]
    if not chunks_on_empty_pages:
        checks.append(
            CheckResult("PASS", "Empty pages did not generate chunks.")
        )
    else:
        pages = sorted({chunk.page_number for chunk in chunks_on_empty_pages})
        checks.append(
            CheckResult(
                "FAIL",
                f"Empty pages produced chunks on page(s): {pages}",
            )
        )

    bad_filenames = [
        chunk.chunk_index
        for chunk in chunks
        if chunk.source_filename != filename
    ]
    if not bad_filenames:
        checks.append(
            CheckResult("PASS", "All chunks retain the source filename.")
        )
    else:
        checks.append(
            CheckResult(
                "FAIL",
                f"Filename mismatch on chunk indexes: {bad_filenames}",
            )
        )

    return checks


def evaluate_document(
    pdf_path: Path,
    tokenizer: Tokenizer,
) -> DocumentEvaluation:
    """Extract, chunk, and evaluate one sample PDF."""
    filename = pdf_path.name
    try:
        pdf_bytes = pdf_path.read_bytes()
        extraction = extract_text_from_pdf(pdf_bytes)
        chunks = chunk_pages(extraction.pages, filename, tokenizer=tokenizer)
    except Exception as exc:  # noqa: BLE001 - diagnostic script should continue
        return DocumentEvaluation(
            filename=filename,
            extraction=ExtractionResult(total_pages=0, pages=[]),
            chunks=[],
            error=f"{type(exc).__name__}: {exc}",
            checks=[
                CheckResult("FAIL", f"Document failed to process: {type(exc).__name__}: {exc}")
            ],
        )

    evaluation = DocumentEvaluation(
        filename=filename,
        extraction=extraction,
        chunks=chunks,
        checks=run_integrity_checks(filename, extraction, chunks),
    )

    chunks_by_page: dict[int, list[TextChunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_page[chunk.page_number].append(chunk)

    for page in extraction.pages:
        page_chunks = sorted(
            chunks_by_page.get(page.page_number, []),
            key=lambda item: item.chunk_index,
        )
        evaluation.preservation_notes.extend(
            diagnose_text_preservation(page, page_chunks, tokenizer)
        )

    return evaluation


def print_separator(title: str | None = None) -> None:
    """Print a report section divider."""
    line = "=" * 88
    print(line)
    if title:
        print(title)
        print(line)


def print_document_report(evaluation: DocumentEvaluation) -> None:
    """Render the per-document summary, checks, and full chunk dump."""
    print_separator(f"DOCUMENT: {evaluation.filename}")

    if evaluation.error:
        print(f"ERROR: {evaluation.error}")
        print()
        return

    pages = evaluation.extraction.pages
    text_pages = [page for page in pages if page.has_text and page.text.strip()]
    chunks = evaluation.chunks
    token_counts = [chunk.token_count for chunk in chunks]
    chunks_per_page = Counter(chunk.page_number for chunk in chunks)
    oversized = [
        chunk
        for chunk in chunks
        if chunk.token_count > settings.chunk_max_tokens
    ]
    empty_chunks = [chunk for chunk in chunks if not chunk.text.strip()]

    print(f"Filename                      : {evaluation.filename}")
    print(f"Total PDF pages               : {evaluation.extraction.total_pages}")
    print(f"Pages with extractable text   : {len(text_pages)}")
    print(f"Total chunks generated        : {len(chunks)}")
    if token_counts:
        average = statistics.mean(token_counts)
        print(f"Average chunk token count     : {average:.2f}")
        print(f"Min chunk token count         : {min(token_counts)}")
        print(f"Max chunk token count         : {max(token_counts)}")
    else:
        print("Average chunk token count     : n/a (no chunks)")
        print("Min chunk token count         : n/a")
        print("Max chunk token count         : n/a")

    print("Chunks per page               :")
    if chunks_per_page:
        for page_number in sorted(chunks_per_page):
            print(f"  - page {page_number}: {chunks_per_page[page_number]} chunk(s)")
    else:
        print("  - none")

    print(
        f"Chunks exceeding max ({settings.chunk_max_tokens}) : "
        f"{len(oversized)}"
    )
    if oversized:
        for chunk in oversized:
            print(
                f"  - chunk #{chunk.chunk_index} page {chunk.page_number}: "
                f"{chunk.token_count} tokens"
            )

    print(f"Empty/whitespace-only chunks  : {len(empty_chunks)}")
    if empty_chunks:
        for chunk in empty_chunks:
            print(
                f"  - chunk #{chunk.chunk_index} page {chunk.page_number}"
            )

    print()
    print("Integrity checks:")
    for check in evaluation.checks:
        print(f"  [{check.severity}] {check.message}")

    print()
    print("Text-preservation diagnostic:")
    if evaluation.preservation_notes:
        for note in evaluation.preservation_notes:
            print(f"  - {note}")
    else:
        print("  - No notes.")

    print()
    print("Detailed chunk inspection:")
    if not chunks:
        print("  (no chunks)")
        print()
        return

    for chunk in chunks:
        print("-" * 88)
        print(f"chunk_index   : {chunk.chunk_index}")
        print(f"page_number   : {chunk.page_number}")
        print(f"token_count   : {chunk.token_count}")
        print("text:")
        print(chunk.text)
    print()


def print_overall_summary(evaluations: list[DocumentEvaluation]) -> None:
    """Print cross-document summary and attention items."""
    print_separator("OVERALL SUMMARY")

    processed_ok = [item for item in evaluations if item.error is None]
    failed = [item for item in evaluations if item.error is not None]
    print(f"Documents requested           : {len(SAMPLE_FILENAMES)}")
    print(f"Documents processed           : {len(processed_ok)}")
    print(f"Documents with hard errors    : {len(failed)}")

    total_chunks = sum(len(item.chunks) for item in processed_ok)
    print(f"Total chunks across corpus    : {total_chunks}")
    print(f"Configured max chunk tokens   : {settings.chunk_max_tokens}")
    print(f"Configured overlap tokens     : {settings.chunk_overlap_tokens}")
    print(f"Tokenizer encoding            : {settings.tokenizer_encoding}")

    fail_count = sum(
        1
        for item in evaluations
        for check in item.checks
        if check.severity == "FAIL"
    )
    warn_count = sum(
        1
        for item in evaluations
        for note in item.preservation_notes
        if note.startswith("DIAGNOSTIC WARNING")
    )
    gap_count = sum(
        1
        for item in evaluations
        for note in item.preservation_notes
        if note.startswith("CONFIRMED GAP")
    )

    print(f"Integrity FAIL checks         : {fail_count}")
    print(f"Preservation warnings         : {warn_count}")
    print(f"Confirmed preservation gaps   : {gap_count}")
    print()

    attention: list[str] = []
    if failed:
        attention.append(
            "Hard processing failures: "
            + ", ".join(f"{item.filename} ({item.error})" for item in failed)
        )

    for item in evaluations:
        for check in item.checks:
            if check.severity == "FAIL":
                attention.append(f"{item.filename}: {check.message}")
        for note in item.preservation_notes:
            if note.startswith("CONFIRMED GAP") or note.startswith("DIAGNOSTIC WARNING"):
                attention.append(f"{item.filename}: {note}")

    print("Issues requiring attention:")
    if attention:
        for issue in attention:
            print(f"  - {issue}")
    else:
        print("  - None. All five documents processed with passing integrity checks.")
    print()


def main() -> int:
    """Entry point for the chunking evaluation report."""
    print_separator("EvidenceDesk extraction + chunking evaluation")
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"Sample directory : {SAMPLE_DOCUMENTS_DIR}")
    print(f"Max tokens       : {settings.chunk_max_tokens}")
    print(f"Overlap tokens   : {settings.chunk_overlap_tokens}")
    print(f"Tokenizer        : {settings.tokenizer_encoding}")
    print()

    if not SAMPLE_DOCUMENTS_DIR.is_dir():
        print(f"ERROR: sample_documents directory not found at {SAMPLE_DOCUMENTS_DIR}")
        return 1

    missing = [
        name
        for name in SAMPLE_FILENAMES
        if not (SAMPLE_DOCUMENTS_DIR / name).is_file()
    ]
    if missing:
        print("ERROR: Missing required sample PDF(s):")
        for name in missing:
            print(f"  - {name}")
        return 1

    tokenizer = get_default_tokenizer(settings.tokenizer_encoding)
    evaluations = [
        evaluate_document(SAMPLE_DOCUMENTS_DIR / name, tokenizer)
        for name in SAMPLE_FILENAMES
    ]

    for evaluation in evaluations:
        print_document_report(evaluation)

    print_overall_summary(evaluations)

    hard_failures = any(
        evaluation.error is not None
        or any(check.severity == "FAIL" for check in evaluation.checks)
        or any(note.startswith("CONFIRMED GAP") for note in evaluation.preservation_notes)
        for evaluation in evaluations
    )
    return 1 if hard_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
