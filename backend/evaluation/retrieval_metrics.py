"""Ranking and context metrics for one question's selected passages. Pure functions.

Relevance is page-level: a passage is relevant when its (file, page) is one of the question's
expected source pages. Gain is 1 only for the first passage covering each expected page, so a
second chunk of the same page adds context size but no gain. These are retrieval measurements;
they say nothing about the answer a model writes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

Pair = tuple[str, int | None]


def passage_metrics(selected: Sequence[Pair], tokens: Sequence[int], expected: Sequence[Pair]) -> dict[str, Any]:
    expected_set = set(expected)
    covered: set[Pair] = set()
    gains: list[int] = []
    for pair in selected:
        if pair in expected_set and pair not in covered:
            covered.add(pair)
            gains.append(1)
        else:
            gains.append(0)
    first = next((i for i, pair in enumerate(selected, start=1) if pair in expected_set), None)
    dcg = sum(gain / math.log2(i + 1) for i, gain in enumerate(gains, start=1))
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(expected_set), len(selected)) + 1))
    relevant_passages = sum(1 for pair in selected if pair in expected_set)
    expected_files = {name for name, _ in expected_set}
    selected_files = {name for name, _ in selected}
    return {
        "reciprocal_rank": round(1 / first, 4) if first else 0.0,
        "ndcg": round(dcg / ideal, 4) if ideal else 0.0,
        "precision": round(relevant_passages / len(selected), 4) if selected else 0.0,
        "expected_pages_covered": len(covered),
        "expected_pages": len(expected_set),
        "all_pages_covered": covered == expected_set,
        "all_sources_covered": expected_files <= selected_files,
        "passages": len(selected),
        "context_tokens": sum(tokens),
    }


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Means over questions that have expected pages; context size over every question."""
    scored = [row for row in rows if row["expected_pages"]]
    n = len(scored)

    def mean(key: str, pool: Sequence[dict[str, Any]]) -> float | None:
        return round(sum(float(row[key]) for row in pool) / len(pool), 4) if pool else None

    return {
        "questions_with_expected_pages": n,
        "mrr": mean("reciprocal_rank", scored),
        "ndcg": mean("ndcg", scored),
        "precision": mean("precision", scored),
        "all_pages_covered": sum(1 for row in scored if row["all_pages_covered"]),
        "all_sources_covered": sum(1 for row in scored if row["all_sources_covered"]),
        "mean_passages": mean("passages", rows),
        "mean_context_tokens": mean("context_tokens", rows),
        "total_context_tokens": sum(int(row["context_tokens"]) for row in rows),
    }
