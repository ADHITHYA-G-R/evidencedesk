"""Regression suite for the span-first universal chunking engine.

Verifies exact source-slice provenance, mathematical non-whitespace coverage,
Unicode extended grapheme-cluster safety, Indic-script regression fixes,
same-block overlap intervals, custom tokenizer semantics, synthetic sample PDF
corpus budgets and architectural import independence.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import pytest

from app.services.chunking import (
    ChunkedDocument,
    ChunkingConfig,
    ChunkingContractError,
    OversizedGraphemeError,
    chunk_document,
    verify_chunked_document,
)
from app.services.chunking.spans import grapheme_boundary_set
from app.services.extraction import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
    PdfPageLocator,
    SectionInfo,
    SourceLocator,
    create_default_registry,
)
from app.services.tokenization import (
    ByteTokenTokenizer,
    TikTokenTokenizer,
    Tokenizer,
    get_default_tokenizer,
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCUMENTS = BACKEND_ROOT.parent / "sample_documents"
SAMPLE_PDFS = sorted(SAMPLE_DOCUMENTS.glob("*.pdf"))
TEST_IDENTITY = ExtractorIdentity("test-extractor", "1")


@pytest.fixture(scope="module")
def tokenizer() -> TikTokenTokenizer:
    return get_default_tokenizer("cl100k_base")


def _doc(*block_texts: str, same_page: bool = False) -> NormalizedDocument:
    blocks = [
        ExtractedBlock(
            index=idx,
            text=text,
            locator=PdfPageLocator(1 if same_page else idx + 1),
        )
        for idx, text in enumerate(block_texts)
    ]
    return NormalizedDocument(
        document_format=DocumentFormat.PDF,
        mime_type="application/pdf",
        extractor=TEST_IDENTITY,
        blocks=blocks,
    )


def assert_provenance_and_coverage(
    chunked: ChunkedDocument,
    source: NormalizedDocument,
    tok: Tokenizer,
    *,
    expect_no_introduced_replacement: bool = True,
) -> None:
    """Assert every exact-slice, coordinate, grapheme, token and coverage invariant."""
    verify_chunked_document(chunked, source, tokenizer=tok)

    assert chunked.total_blocks == len(source.blocks)
    assert [c.chunk_index for c in chunked.chunks] == list(range(len(chunked.chunks)))

    covered_by_block: dict[int, set[int]] = {b.index: set() for b in source.blocks}
    boundaries_by_block = {b.index: grapheme_boundary_set(b.text) for b in source.blocks}

    prev_by_block: dict[int, tuple[int, int]] = {}
    for chunk in chunked.chunks:
        block = source.blocks[chunk.block_index]
        assert 0 <= chunk.char_start < chunk.char_end <= len(block.text)
        assert chunk.text == block.text[chunk.char_start : chunk.char_end]
        assert chunk.char_start in boundaries_by_block[block.index]
        assert chunk.char_end in boundaries_by_block[block.index]
        assert chunk.locator == block.locator
        assert chunk.section == block.section
        assert chunk.content_type is block.content_type
        assert 1 <= chunk.token_count == tok.count(chunk.text) <= chunked.chunking_config.max_tokens

        if expect_no_introduced_replacement and "\ufffd" not in block.text:
            assert "\ufffd" not in chunk.text

        if block.index in prev_by_block:
            prev_start, prev_end = prev_by_block[block.index]
            assert prev_start < chunk.char_start
            assert prev_end < chunk.char_end
        prev_by_block[block.index] = (chunk.char_start, chunk.char_end)

        covered_by_block[block.index].update(range(chunk.char_start, chunk.char_end))

    for block in source.blocks:
        required = {idx for idx, ch in enumerate(block.text) if not ch.isspace()}
        if not required:
            assert covered_by_block[block.index] == set()
        else:
            assert required.issubset(covered_by_block[block.index])


# --------------------------------------------------------------------------
# Structural segmentation, whitespace fidelity & repeated identical clauses
# --------------------------------------------------------------------------


def test_repeated_identical_clauses_receive_distinct_exact_source_offsets(
    tokenizer: TikTokenTokenizer,
) -> None:
    repeated = "Clause 9: Liability is capped at invoice value."
    filler = " ".join(f"Supporting audit observation {i} records timeline detail." for i in range(1, 25))
    text = f"{repeated}\n\n{filler}\n\n{repeated}\n\n{filler}\n\n{repeated}"
    source = _doc(text)

    chunked = chunk_document(source, config=ChunkingConfig(45, 8), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    matching = [c for c in chunked.chunks if repeated in c.text]
    assert len(matching) >= 3
    # First appearance starts at 0; final appearance reaches the end of text.
    assert chunked.chunks[0].char_start == 0
    assert chunked.chunks[-1].char_end == len(text)
    assert len({(c.char_start, c.char_end) for c in matching}) == len(matching)


@pytest.mark.parametrize(
    ("label", "text", "budget"),
    [
        ("triple-newlines", "Clause 1: Alpha.\n\n\nClause 2: Beta.\n\n\n\nClause 3: Gamma.", (50, 5)),
        ("crlf-blank-lines", "Para one.\r\n\r\nPara two.\r\n\r\nPara three.\r\n", (6, 1)),
        ("whitespace-blank-lines", "Section A.\n   \t  \nSection B.\n \nSection C.", (6, 1)),
        (
            "pdf-single-newline-wraps",
            "Sentence one ends at a PDF line wrap.\nSentence two continues on the next line.\n1. Heading\nBody text.",
            (12, 3),
        ),
        ("double-spaces-and-tabs", "ColA\tColB\tColC.\nRow1:  10.50.  Row2:  20.75!", (10, 2)),
        ("leading-trailing-blank-space", "  \n\n\t  Verbatim core\n\n\nsecond block  \r\n\n ", (50, 5)),
        ("space-with-combining-mark", " \u0301leading combining space and trailing \u0301  ", (50, 5)),
    ],
    ids=lambda val: val if isinstance(val, str) and len(val) < 30 else "",
)
def test_internal_separators_and_line_endings_are_preserved_verbatim(
    label: str,
    text: str,
    budget: tuple[int, int],
    tokenizer: TikTokenTokenizer,
) -> None:
    source = _doc(text)
    chunked = chunk_document(
        source,
        config=ChunkingConfig(budget[0], budget[1]),
        tokenizer=tokenizer,
    )

    assert_provenance_and_coverage(chunked, source, tokenizer)
    if label == "triple-newlines":
        assert "\n\n\n" in chunked.chunks[0].text
        assert "\n\n\n\n" in chunked.chunks[0].text
    if label == "pdf-single-newline-wraps":
        # Legacy chunk_pages rewrote ".\nSentence" into ". Sentence"; verify never mutated.
        assert all(". Sentence two" not in c.text for c in chunked.chunks)


def test_long_whitespace_free_sentence_subdivides_cleanly_with_monotonic_progress(
    tokenizer: TikTokenTokenizer,
) -> None:
    body = "-".join(f"tokenblock{idx:04d}" for idx in range(1, 500))
    source = _doc(f"STARTMARKER {body} ENDMARKER.")

    chunked = chunk_document(source, config=ChunkingConfig(200, 35), tokenizer=tokenizer)

    assert len(chunked.chunks) >= 5
    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert chunked.chunks[0].text.startswith("STARTMARKER")
    assert chunked.chunks[-1].text.endswith("ENDMARKER.")


# --------------------------------------------------------------------------
# Empty blocks, multi-block isolation & shared-locator blocks
# --------------------------------------------------------------------------


def test_empty_and_whitespace_only_blocks_produce_no_chunks_but_keep_total_blocks(
    tokenizer: TikTokenTokenizer,
) -> None:
    source = _doc("", "   \n\t\r\n  ", "Page three evidence.", "", "Page five evidence.")

    chunked = chunk_document(source, config=ChunkingConfig(50, 10), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert chunked.total_blocks == 5
    assert [(c.chunk_index, c.block_index, c.locator) for c in chunked.chunks] == [
        (0, 2, PdfPageLocator(3)),
        (1, 4, PdfPageLocator(5)),
    ]


def test_document_with_only_empty_blocks_produces_empty_chunk_tuple(
    tokenizer: TikTokenTokenizer,
) -> None:
    source = _doc("", " \n\t ")
    chunked = chunk_document(source, tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert chunked.total_blocks == 2
    assert chunked.chunks == ()


def test_multiple_blocks_sharing_the_same_locator_never_merge_or_cross_overlap(
    tokenizer: TikTokenTokenizer,
) -> None:
    """Two blocks on page 1 keep separate block_index and local [char_start, char_end)."""
    block_zero_text = " ".join(f"ALPHA_{i} clause text." for i in range(40))
    block_one_text = "BETA_0 starts a distinct block on the same page."
    blocks = (
        ExtractedBlock(
            0,
            block_zero_text,
            PdfPageLocator(1),
            section=SectionInfo(("1. Scope",)),
        ),
        ExtractedBlock(
            1,
            block_one_text,
            PdfPageLocator(1),
            section=SectionInfo(("2. Exceptions",)),
        ),
    )
    source = NormalizedDocument(DocumentFormat.PDF, "application/pdf", TEST_IDENTITY, blocks)

    chunked = chunk_document(source, config=ChunkingConfig(40, 15), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    b0_chunks = [c for c in chunked.chunks if c.block_index == 0]
    b1_chunks = [c for c in chunked.chunks if c.block_index == 1]
    assert len(b0_chunks) >= 2 and len(b1_chunks) == 1
    assert all(c.locator == PdfPageLocator(1) for c in chunked.chunks)
    assert b1_chunks[0].char_start == 0
    assert "ALPHA_" not in b1_chunks[0].text
    assert b1_chunks[0].section == SectionInfo(("2. Exceptions",))


def test_custom_locator_types_flow_through_unchanged(tokenizer: TikTokenTokenizer) -> None:
    @dataclass(frozen=True)
    class SlideNotesLocator(SourceLocator):
        kind: ClassVar[str] = "pptx.notes"
        unit: ClassVar[str] = "notes"
        slide_number: int

        def describe(self) -> str:
            return f"slide {self.slide_number} notes"

    source = NormalizedDocument(
        DocumentFormat.PDF,
        "application/pdf",
        TEST_IDENTITY,
        (ExtractedBlock(0, "Speaker note: confirm Q3 audit numbers.", SlideNotesLocator(4)),),
    )
    chunked = chunk_document(source, tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert chunked.chunks[0].locator == SlideNotesLocator(4)
    assert chunked.chunks[0].unit == "notes"


# --------------------------------------------------------------------------
# Adversarial Unicode & legacy Indic-script crash regressions
# --------------------------------------------------------------------------


def test_legacy_tamil_and_devanagari_crash_inputs_succeed_at_default_500_75(
    tokenizer: TikTokenTokenizer,
) -> None:
    """Exact inputs that raised RuntimeError in chunk_pages at max_tokens=500, overlap=75."""
    tamil = "தமிழ் " + ("தமிழ்" * 200)
    devanagari = "अन्वेषण" * 150
    source = _doc(tamil, devanagari)

    chunked = chunk_document(source, config=ChunkingConfig(500, 75), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert len([c for c in chunked.chunks if c.block_index == 0]) >= 3
    assert len([c for c in chunked.chunks if c.block_index == 1]) >= 3


@pytest.mark.parametrize(
    ("name", "text", "max_tokens", "overlap_tokens"),
    [
        ("tamil-conjuncts", "தமிழ் மொழி ஆவணப் பகுப்பாய்வு மற்றும் ஆதாரச் சரிபார்ப்பு. " * 12, 35, 8),
        ("devanagari-danda", "अनुच्छेद ४: भुगतान ३० दिनों के भीतर किया जाएगा। अपवाद लागू हैं॥ " * 12, 35, 8),
        ("cjk-no-spaces", "第一条：买方应在收到合格发票后三十日内付款。第二条：争议金额在解决前暂缓支付。" * 10, 30, 6),
        ("arabic-rtl", "المادة ١: يتم السداد خلال ٣٠ يوماً من استلام الفاتورة؟ نعم، ما لم يوجد اعتراض. " * 10, 35, 8),
        ("nfd-combining", ("Cafe\u0301 re\u0301sume\u0301 a\u0300\u0302 o\u0308\u0304 " * 25), 25, 6),
        ("basic-emoji-stream", "😀😃😄😁😆😅🤣😂" * 20, 15, 4),
        ("skin-tone-and-zwj-professions", "👍🏽👎🏿👩🏿‍🔬👨🏻‍🚒🧑🏾‍⚖️" * 15, 22, 5),
        ("regional-indicator-flags", "🇮🇳🇺🇸🇯🇵🇩🇪🇧🇷🇬🇧" * 15, 16, 4),
        ("zwj-family-clusters", "👨‍👩‍👧‍👦" * 25, 36, 18),
    ],
)
def test_adversarial_unicode_scripts_and_grapheme_clusters(
    name: str,
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    tokenizer: TikTokenTokenizer,
) -> None:
    source = _doc(text)
    chunked = chunk_document(
        source,
        config=ChunkingConfig(max_tokens, overlap_tokens),
        tokenizer=tokenizer,
    )

    assert len(chunked.chunks) >= 2, f"{name} did not split into multiple chunks"
    assert_provenance_and_coverage(chunked, source, tokenizer)


def test_existing_replacement_character_in_source_is_preserved_verbatim(
    tokenizer: TikTokenTokenizer,
) -> None:
    text = "Imported log line with pre-existing \ufffd replacement marker at byte 42."
    source = _doc(text)

    chunked = chunk_document(source, config=ChunkingConfig(8, 2), tokenizer=tokenizer)

    assert_provenance_and_coverage(
        chunked,
        source,
        tokenizer,
        expect_no_introduced_replacement=False,
    )
    ufffd_pos = text.index("\ufffd")
    covering = [c for c in chunked.chunks if c.char_start <= ufffd_pos < c.char_end]
    assert covering and "\ufffd" in covering[0].text


def test_small_budget_distinguishes_chunkable_ascii_from_oversized_graphemes(
    tokenizer: TikTokenTokenizer,
) -> None:
    # Single-token ASCII graphemes succeed even at max_tokens=1, overlap_tokens=0.
    ascii_doc = _doc("a b c d")
    chunked = chunk_document(ascii_doc, config=ChunkingConfig(1, 0), tokenizer=tokenizer)
    assert_provenance_and_coverage(chunked, ascii_doc, tokenizer)
    assert [c.text for c in chunked.chunks] == ["a", "b", "c", "d"]

    # '😀' requires 2 cl100k_base tokens; at max_tokens=1 it is mathematically indivisible.
    with pytest.raises(OversizedGraphemeError) as emoji_exc:
        chunk_document(_doc("😀"), config=ChunkingConfig(1, 0), tokenizer=tokenizer)
    assert emoji_exc.value.token_count == 2
    assert emoji_exc.value.max_tokens == 1
    assert "😀" not in str(emoji_exc.value)

    # '👨‍👩‍👧‍👦' is one UAX #29 grapheme requiring 18 cl100k_base tokens.
    with pytest.raises(OversizedGraphemeError) as zwj_exc:
        chunk_document(_doc("ok", "👨‍👩‍👧‍👦"), config=ChunkingConfig(10, 2), tokenizer=tokenizer)
    # Block 0 succeeded internally, but no partial result is returned when block 1 fails.
    assert zwj_exc.value.block_index == 1
    assert zwj_exc.value.char_start == 0
    assert zwj_exc.value.char_end == len("👨‍👩‍👧‍👦")
    assert zwj_exc.value.token_count == 18


# --------------------------------------------------------------------------
# Overlap interval semantics
# --------------------------------------------------------------------------


def test_same_block_overlap_shares_exact_source_intervals_within_target_budget(
    tokenizer: TikTokenTokenizer,
) -> None:
    sentences = [
        f"Clause {idx:02d} requires documented signoff within {10 + idx} calendar days."
        for idx in range(1, 30)
    ]
    text = " ".join(sentences)
    source = _doc(text)
    config = ChunkingConfig(max_tokens=70, overlap_tokens=20)

    chunked = chunk_document(source, config=config, tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert len(chunked.chunks) >= 5
    for prev, curr in zip(chunked.chunks, chunked.chunks[1:], strict=False):
        assert curr.char_start < prev.char_end, "expected positive interval overlap"
        shared = text[curr.char_start : prev.char_end]
        assert prev.text.endswith(shared)
        assert curr.text.startswith(shared)
        # Exact shared source substring never exceeds target overlap_tokens.
        assert tokenizer.count(shared) <= config.overlap_tokens


def test_zero_overlap_config_produces_strictly_disjoint_intervals(
    tokenizer: TikTokenTokenizer,
) -> None:
    text = " ".join(f"Item {idx} recorded." for idx in range(1, 40))
    source = _doc(text)

    chunked = chunk_document(source, config=ChunkingConfig(25, 0), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert len(chunked.chunks) >= 3
    for prev, curr in zip(chunked.chunks, chunked.chunks[1:], strict=False):
        assert prev.char_end <= curr.char_start


def test_entering_oversized_segment_preserves_overlap_when_budget_allows(
    tokenizer: TikTokenTokenizer,
) -> None:
    intro = "Context preamble explains that all tokenblocks below belong to Exhibit B."
    oversized = "-".join(f"tokenblock{idx:04d}" for idx in range(1, 120))
    source = _doc(f"{intro}\n\n{oversized}")

    chunked = chunk_document(source, config=ChunkingConfig(80, 15), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    assert len(chunked.chunks) >= 3
    # Unlike legacy chunk_pages (which dropped overlap to 0 entering a token window),
    # chunk 1 retains trailing overlap from chunk 0.
    assert chunked.chunks[1].char_start < chunked.chunks[0].char_end


# --------------------------------------------------------------------------
# Custom Tokenizer compatibility & non-monotonic count resilience
# --------------------------------------------------------------------------


class CharCountTokenizer:
    """Minimal Tokenizer without ByteTokenTokenizer or explicit tokenizer_id."""

    def encode(self, text: str) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(t) for t in tokens)

    def count(self, text: str) -> int:
        return len(text)


class NamedNonMonotonicTokenizer:
    """Custom tokenizer whose token count can decrease when a longer word completes."""

    tokenizer_id = "custom:non-monotonic-v1"

    def encode(self, text: str) -> list[int]:
        return [0] * self.count(text)

    def decode(self, tokens: list[int]) -> str:
        raise AssertionError("chunk_document must never call Tokenizer.decode()")

    def count(self, text: str) -> int:
        if not text:
            return 0
        # Complete markers "unbelievable" collapse to 1 token while prefixes cost more.
        collapsed = text.replace("unbelievable", "X")
        return len(collapsed)


def test_custom_tokenizer_without_raw_bytes_has_truthful_id_and_exact_coverage() -> None:
    tok = CharCountTokenizer()
    assert not isinstance(tok, ByteTokenTokenizer)
    text = "Alpha beta.\n\n" + ("ContinuousLongIdentifierWithoutSpaces" * 4) + "\n\nOmega."
    source = _doc(text)

    chunked = chunk_document(source, config=ChunkingConfig(40, 10), tokenizer=tok)

    assert_provenance_and_coverage(chunked, source, tok)
    assert chunked.tokenizer_id.startswith("custom:")
    assert "CharCountTokenizer" in chunked.tokenizer_id
    assert "cl100k_base" not in chunked.tokenizer_id


def test_non_monotonic_custom_tokenizer_never_calls_decode_or_exceeds_budget() -> None:
    tok = NamedNonMonotonicTokenizer()
    text = "unbelievable" * 8
    source = _doc(text)

    chunked = chunk_document(source, config=ChunkingConfig(5, 1), tokenizer=tok)

    assert_provenance_and_coverage(chunked, source, tok)
    assert chunked.tokenizer_id == "custom:non-monotonic-v1"


def test_broken_tokenizer_contracts_raise_explicit_contract_error() -> None:
    class ZeroCountTokenizer(CharCountTokenizer):
        def count(self, text: str) -> int:
            return 0

    class BadByteLengthsTokenizer(CharCountTokenizer):
        def encode_token_byte_lengths(self, text: str) -> list[int]:
            return [999]  # does not match len(text.encode("utf-8"))

    source = _doc("Valid source text.")
    with pytest.raises(ChunkingContractError, match="expected >= 1"):
        chunk_document(source, tokenizer=ZeroCountTokenizer())
    with pytest.raises(ChunkingContractError, match="do not sum"):
        chunk_document(source, tokenizer=BadByteLengthsTokenizer())


# --------------------------------------------------------------------------
# Synthetic sample PDF corpus & domain evidence passages
# --------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [(30, 8), (80, 15), (200, 40), (500, 75)])
@pytest.mark.parametrize("pdf_path", SAMPLE_PDFS, ids=[p.name for p in SAMPLE_PDFS])
def test_universal_extraction_and_chunking_across_all_sample_pdfs(
    pdf_path: Path,
    budget: tuple[int, int],
    tokenizer: TikTokenTokenizer,
) -> None:
    registry = create_default_registry()
    normalized = registry.extract("pdf", pdf_path.read_bytes())
    chunked = chunk_document(
        normalized,
        config=ChunkingConfig(budget[0], budget[1]),
        tokenizer=tokenizer,
    )

    assert_provenance_and_coverage(chunked, normalized, tokenizer)
    assert chunked == chunk_document(
        normalized,
        config=ChunkingConfig(budget[0], budget[1]),
        tokenizer=tokenizer,
    )


def test_investigative_domain_clauses_preserve_negations_exceptions_and_na_markers(
    tokenizer: TikTokenTokenizer,
) -> None:
    """Verify source integrity on policy exceptions, unapproved proposals and N/A rows."""
    policy_block = (
        "1. Scope\n"
        "Contractors are covered only when their contract expressly incorporates this policy.\n"
        "3. Air travel\n"
        "Business class is not reimbursable unless the CEO grants a written exception "
        "for a flight itinerary exceeding 8 hours."
    )
    minutes_block = (
        "Agenda item 1 - Hotel reimbursement ceiling\n"
        "Daniel proposed increasing the Tier 1 ceiling from INR 6,500 to INR 7,200 per night.\n"
        "Decision\n"
        "No policy change was approved. The proposal was deferred pending cost analysis."
    )
    table_block = "Sample\npH\nConductivity (µS/cm)\nNote\nB-01\nN/A\n—\nInstrument fault"
    source = _doc(policy_block, minutes_block, table_block)

    chunked = chunk_document(source, config=ChunkingConfig(38, 12), tokenizer=tokenizer)

    assert_provenance_and_coverage(chunked, source, tokenizer)
    joined_per_block = {
        idx: [c.text for c in chunked.chunks if c.block_index == idx] for idx in range(3)
    }
    assert any("not reimbursable unless" in t for t in joined_per_block[0])
    assert any("only when their contract expressly incorporates" in t for t in joined_per_block[0])
    assert any("No policy change was approved." in t for t in joined_per_block[1])
    assert any("B-01\nN/A\n—\nInstrument fault" in t for t in joined_per_block[2])


# --------------------------------------------------------------------------
# Subprocess import-independence & pipeline non-wiring checks
# --------------------------------------------------------------------------


def _run_python(code: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(BACKEND_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["EVIDENCEDESK_DATABASE_URL"] = f"sqlite:///{tmp_path / 'subprocess-guard.db'}"
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_chunking_package_is_independent_of_web_db_settings_schemas_and_legacy_chunker(
    tmp_path: Path,
) -> None:
    code = (
        "import sys\n"
        "import app.services.chunking\n"
        "forbidden = [\n"
        "    'fastapi', 'starlette', 'sqlalchemy', 'alembic', 'pydantic',\n"
        "    'app.db', 'app.api', 'app.main', 'app.core.config', 'app.schemas',\n"
        "    'app.services.storage', 'app.services.document_processing',\n"
        "    'app.services.document_ingestion', 'app.services.text_chunking',\n"
        "]\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print('LOADED:' + ','.join(loaded))\n"
    )
    completed = _run_python(code, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "LOADED:"


def test_production_application_integrates_universal_chunking_without_legacy_chunker(
    tmp_path: Path,
) -> None:
    code = (
        "import sys\n"
        "import app.main\n"
        "used = any(name.startswith('app.services.chunking') for name in sys.modules)\n"
        "legacy = any(name.startswith('app.services.text_chunking') for name in sys.modules)\n"
        "print(f'USES_CHUNKING:{used}|USES_LEGACY:{legacy}')\n"
    )
    completed = _run_python(code, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "USES_CHUNKING:True|USES_LEGACY:False"
