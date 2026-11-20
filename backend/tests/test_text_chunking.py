"""Unit tests for token-based hybrid document chunking."""

from __future__ import annotations

from app.core.config import settings
from app.services.pdf_extraction import PageExtraction
from app.services.text_chunking import chunk_pages
from app.services.tokenization import TikTokenTokenizer, get_default_tokenizer


def _tokenizer() -> TikTokenTokenizer:
    return get_default_tokenizer(settings.tokenizer_encoding)


def _page(page_number: int, text: str, *, has_text: bool | None = None) -> PageExtraction:
    resolved_has_text = has_text if has_text is not None else bool(text.strip())
    return PageExtraction(
        page_number=page_number,
        text=text,
        has_text=resolved_has_text,
    )


def _fill_to_token_count(seed: str, minimum_tokens: int, tokenizer: TikTokenTokenizer) -> str:
    """Repeat ``seed`` until the resulting text has at least ``minimum_tokens`` tokens."""
    parts = [seed]
    text = seed
    while tokenizer.count(text) < minimum_tokens:
        parts.append(seed)
        text = " ".join(parts)
    return text


def test_short_page_produces_one_chunk() -> None:
    tokenizer = _tokenizer()
    pages = [_page(1, "EvidenceDesk short page.")]

    chunks = chunk_pages(pages, "short.pdf", tokenizer=tokenizer)

    assert len(chunks) == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].page_number == 1
    assert chunks[0].source_filename == "short.pdf"
    assert chunks[0].text == "EvidenceDesk short page."
    assert chunks[0].token_count == tokenizer.count(chunks[0].text)
    assert chunks[0].token_count < settings.chunk_max_tokens


def test_long_page_produces_multiple_chunks_within_limit() -> None:
    tokenizer = _tokenizer()
    long_text = _fill_to_token_count(
        "Hybrid chunking keeps evidence grounded and reviewable.",
        settings.chunk_max_tokens + 120,
        tokenizer,
    )
    pages = [_page(1, long_text)]

    chunks = chunk_pages(pages, "long.pdf", tokenizer=tokenizer)

    assert len(chunks) >= 2
    assert all(chunk.token_count <= settings.chunk_max_tokens for chunk in chunks)
    assert all(chunk.token_count == tokenizer.count(chunk.text) for chunk in chunks)


def test_overlap_applied_within_same_page() -> None:
    tokenizer = _tokenizer()
    long_text = _fill_to_token_count(
        "Same-page overlap should restate trailing evidence tokens.",
        settings.chunk_max_tokens + 200,
        tokenizer,
    )
    chunks = chunk_pages([_page(1, long_text)], "overlap.pdf", tokenizer=tokenizer)

    assert len(chunks) >= 2
    overlap_prefix = tokenizer.decode(
        tokenizer.encode(chunks[0].text)[-settings.chunk_overlap_tokens :]
    )
    assert chunks[1].text.startswith(overlap_prefix)


def test_no_overlap_across_page_boundaries() -> None:
    tokenizer = _tokenizer()
    page_one = _fill_to_token_count(
        "Page one unique marker ALPHA continues with review notes.",
        settings.chunk_max_tokens + 80,
        tokenizer,
    )
    page_two = "Page two unique marker BETA begins cleanly."
    chunks = chunk_pages(
        [_page(1, page_one), _page(2, page_two)],
        "pages.pdf",
        tokenizer=tokenizer,
    )

    page_one_chunks = [chunk for chunk in chunks if chunk.page_number == 1]
    page_two_chunks = [chunk for chunk in chunks if chunk.page_number == 2]
    assert len(page_one_chunks) >= 2
    assert len(page_two_chunks) == 1

    page_one_tail = page_one_chunks[-1].text[-80:]
    assert not page_two_chunks[0].text.startswith(page_one_tail)
    assert "BETA" in page_two_chunks[0].text
    assert "ALPHA" not in page_two_chunks[0].text


def test_empty_pages_produce_no_chunks() -> None:
    pages = [
        _page(1, "", has_text=False),
        _page(2, "   \n\t  ", has_text=False),
        _page(3, "Recovered text on page three."),
    ]

    chunks = chunk_pages(pages, "empty-pages.pdf")

    assert len(chunks) == 1
    assert chunks[0].page_number == 3
    assert chunks[0].chunk_index == 0


def test_page_numbers_and_sequential_indexes_preserved() -> None:
    pages = [
        _page(4, "First visible page."),
        _page(5, "", has_text=False),
        _page(7, "Second visible page."),
    ]

    chunks = chunk_pages(pages, "provenance.pdf")

    assert [chunk.page_number for chunk in chunks] == [4, 7]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert all(chunk.source_filename == "provenance.pdf" for chunk in chunks)


def test_paragraph_boundaries_preferred_when_possible() -> None:
    tokenizer = _tokenizer()
    paragraph_a = "Paragraph A stays intact because it is short."
    paragraph_b = "Paragraph B is also short and packs with A."
    text = f"{paragraph_a}\n\n{paragraph_b}"

    chunks = chunk_pages([_page(1, text)], "paragraphs.pdf", tokenizer=tokenizer)

    assert len(chunks) == 1
    assert paragraph_a in chunks[0].text
    assert paragraph_b in chunks[0].text
    assert "\n\n" in chunks[0].text


def test_oversized_paragraph_splits_on_sentence_boundaries() -> None:
    tokenizer = _tokenizer()
    sentences = [
        f"Sentence number {index} contributes additional factual detail about the case."
        for index in range(1, 80)
    ]
    paragraph = " ".join(sentences)
    assert "\n\n" not in paragraph
    assert tokenizer.count(paragraph) > settings.chunk_max_tokens

    chunks = chunk_pages([_page(1, paragraph)], "sentences.pdf", tokenizer=tokenizer)

    assert len(chunks) >= 2
    # Chunks should generally end on sentence boundaries when packing permits.
    assert any(chunk.text.rstrip().endswith(".") for chunk in chunks[:-1])
    assert all(chunk.token_count <= settings.chunk_max_tokens for chunk in chunks)


def test_oversized_sentence_splits_on_token_boundaries() -> None:
    tokenizer = _tokenizer()
    # A single sentence without whitespace forces token-window splitting.
    oversized_sentence = "Evidence" + ("12345" * 400) + "."
    assert tokenizer.count(oversized_sentence) > settings.chunk_max_tokens

    chunks = chunk_pages(
        [_page(1, oversized_sentence)],
        "token-split.pdf",
        tokenizer=tokenizer,
    )

    assert len(chunks) >= 2
    assert all(chunk.token_count <= settings.chunk_max_tokens for chunk in chunks)
    assert all(chunk.token_count == tokenizer.count(chunk.text) for chunk in chunks)


def test_special_characters_punctuation_and_numbers_preserved() -> None:
    text = (
        "Invoice #A-1001: total = $12,345.67 (approx.).\n\n"
        "Table-like row -> Item@1 | Qty=3 | Rate=9.99 | Notes: 50% off!"
    )

    chunks = chunk_pages([_page(1, text)], "special.pdf")

    assert len(chunks) == 1
    assert "#A-1001" in chunks[0].text
    assert "$12,345.67" in chunks[0].text
    assert "Item@1 | Qty=3 | Rate=9.99" in chunks[0].text
    assert "50% off!" in chunks[0].text


def _leading_overlap(previous: str, current: str, tokenizer: TikTokenTokenizer) -> str:
    """Return the longest token-suffix of ``previous`` that prefixes ``current``."""
    max_overlap = min(settings.chunk_overlap_tokens, tokenizer.count(previous))
    previous_tokens = tokenizer.encode(previous)
    for size in range(max_overlap, -1, -1):
        prefix = tokenizer.decode(previous_tokens[-size:]) if size else ""
        if current.startswith(prefix):
            return prefix
    return ""


def test_extracted_content_is_not_silently_lost() -> None:
    tokenizer = _tokenizer()
    paragraph_one = _fill_to_token_count(
        "Retention check paragraph one with citations [12] and values 3.14159.",
        220,
        tokenizer,
    )
    paragraph_two = _fill_to_token_count(
        "Retention check paragraph two keeps punctuation, emails a@b.co, and paths C:\\Evidence\\File.",
        220,
        tokenizer,
    )
    paragraph_three = _fill_to_token_count(
        "Retention check paragraph three finishes the page with marker OMEGA-END.",
        220,
        tokenizer,
    )
    page_text = "\n\n".join([paragraph_one, paragraph_two, paragraph_three])
    assert tokenizer.count(page_text) > settings.chunk_max_tokens

    chunks = chunk_pages([_page(1, page_text)], "retention.pdf", tokenizer=tokenizer)

    reconstructed = chunks[0].text
    for previous, current in zip(chunks, chunks[1:], strict=False):
        overlap = _leading_overlap(previous.text, current.text, tokenizer)
        reconstructed += current.text[len(overlap) :]

    assert reconstructed == page_text
    assert "OMEGA-END" in reconstructed
    assert all(chunk.token_count <= settings.chunk_max_tokens for chunk in chunks)
    assert all(chunk.token_count == tokenizer.count(chunk.text) for chunk in chunks)
