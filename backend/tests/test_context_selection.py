"""Adaptive context selection and the retrieval metrics. Pure functions; no model, no database."""

from __future__ import annotations

import math

import pytest

from app.services.extraction import BlockContentType, PdfPageLocator
from app.services.retrieval import RetrievedEvidence, fixed_context, select_context
from evaluation.retrieval_metrics import passage_metrics, summarize


def _ev(
    idx: int,
    *,
    lexical: float | None,
    semantic: float | None = None,
    tokens: int = 400,
    doc: str = "doc-a",
) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=f"c{idx}", document_id=doc, filename=f"{doc}.pdf", chunk_index=idx, block_index=0,
        char_start=0, char_end=10, text="text", token_count=tokens, locator=PdfPageLocator(idx + 1), section=None,
        content_type=BlockContentType.TEXT, retrieval_channels=("lexical",), lexical_rank=idx + 1,
        lexical_score=lexical, semantic_rank=None, semantic_score=semantic, rrf_score=1 / (60 + idx + 1),
    )


PARAMS = {"min_passages": 2, "token_budget": 3000, "relative_floor": 0.3, "semantic_margin": 0.06}


def test_strong_matches_are_kept_and_weak_tails_dropped() -> None:
    ranked = [_ev(0, lexical=10.0), _ev(1, lexical=2.0), _ev(2, lexical=8.0), _ev(3, lexical=2.5), _ev(4, lexical=1.0)]
    selection = select_context(ranked, max_passages=8, **PARAMS)
    # The first two are always kept (min_passages), even though the second is weak.
    assert [e.chunk_id for e in selection.evidences] == ["c0", "c1", "c2"]
    assert selection.dropped == {"weak_relative_match": 2}
    assert selection.candidates == 5 and selection.selected_tokens == 1200 and selection.candidate_tokens == 2000


def test_semantic_closeness_keeps_a_passage_with_a_weak_lexical_score() -> None:
    ranked = [
        _ev(0, lexical=10.0, semantic=0.80),
        _ev(1, lexical=9.0, semantic=0.70),
        _ev(2, lexical=1.0, semantic=0.77),  # paraphrase: few shared words, close in meaning
        _ev(3, lexical=None, semantic=0.60),
    ]
    selection = select_context(ranked, max_passages=8, **PARAMS)
    assert [e.chunk_id for e in selection.evidences] == ["c0", "c1", "c2"]


def test_token_budget_bounds_context_but_never_empties_it() -> None:
    ranked = [_ev(i, lexical=10.0, tokens=1200) for i in range(5)]
    selection = select_context(ranked, max_passages=8, **PARAMS)
    assert len(selection.evidences) == 2 and selection.dropped == {"token_budget": 3}
    huge = select_context([_ev(0, lexical=1.0, tokens=50_000)], max_passages=8, **PARAMS)
    assert len(huge.evidences) == 1  # the best passage always goes, whatever its size


def test_max_passages_caps_and_fixed_strategy_sends_everything() -> None:
    ranked = [_ev(i, lexical=10.0, tokens=100) for i in range(10)]
    assert len(select_context(ranked, max_passages=4, **PARAMS).evidences) == 4
    fixed = fixed_context(ranked, max_passages=8)
    assert len(fixed.evidences) == 8 and fixed.strategy == "fixed" and fixed.as_dict()["dropped"] == {}
    assert select_context([], max_passages=8, **PARAMS).as_dict()["selected"] == 0


def test_ranking_metrics_use_page_level_gain() -> None:
    expected = [("a.pdf", 1), ("b.pdf", 1)]
    selected = [("x.pdf", 1), ("a.pdf", 1), ("a.pdf", 1), ("b.pdf", 1)]
    m = passage_metrics(selected, [100, 200, 200, 300], expected)
    assert m["reciprocal_rank"] == 0.5
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # gains at ranks 2 and 4; the repeat page adds none
    ideal = 1 + 1 / math.log2(3)
    assert m["ndcg"] == pytest.approx(dcg / ideal, abs=1e-4)
    assert m["precision"] == 0.75 and m["all_pages_covered"] and m["all_sources_covered"]
    assert m["context_tokens"] == 800 and m["passages"] == 4

    partial = passage_metrics([("a.pdf", 2), ("b.pdf", 3)], [10, 10], expected)
    assert partial["reciprocal_rank"] == 0.0 and partial["all_pages_covered"] is False
    assert partial["all_sources_covered"] is True  # right documents, wrong pages

    summary = summarize([m, partial, passage_metrics([("a.pdf", 1)], [50], [])])
    assert summary["questions_with_expected_pages"] == 2
    assert summary["mrr"] == 0.25 and summary["all_pages_covered"] == 1
    assert summary["total_context_tokens"] == 870  # context size counts every question
