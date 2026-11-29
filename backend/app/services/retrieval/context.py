"""Adaptive selection of the passages sent to the model.

Retrieval ranks candidates; this step decides how many of them the model actually reads. A
fixed top-k sends weak matches whenever a question is narrow, which costs tokens and invites the
model to cite marginal text. Selection here is deterministic and uses only the retrieval scores:

* the strongest ``min_passages`` candidates are always kept;
* a further candidate is kept only if it is a strong match relative to the best one (BM25 score
  ratio, or cosine within a margin of the best semantic score) and fits the token budget.

Dropping a passage never changes verification: the model can only cite what it was given.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from app.services.retrieval.models import RetrievedEvidence


@dataclass(frozen=True, slots=True)
class ContextSelection:
    evidences: tuple[RetrievedEvidence, ...]
    candidates: int
    selected_tokens: int
    candidate_tokens: int
    dropped: dict[str, int] = field(default_factory=dict)
    strategy: str = "adaptive"

    def as_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "candidates": self.candidates,
            "selected": len(self.evidences),
            "selected_tokens": self.selected_tokens,
            "candidate_tokens": self.candidate_tokens,
            "dropped": dict(self.dropped),
        }


def _is_strong(
    evidence: RetrievedEvidence,
    *,
    lexical_top: float,
    semantic_top: float | None,
    relative_floor: float,
    semantic_margin: float,
) -> bool:
    if lexical_top > 0 and evidence.lexical_score is not None:
        if evidence.lexical_score / lexical_top >= relative_floor:
            return True
    if semantic_top is not None and evidence.semantic_score is not None:
        if semantic_top - evidence.semantic_score <= semantic_margin:
            return True
    return False


def select_context(
    ranked: Sequence[RetrievedEvidence],
    *,
    max_passages: int,
    min_passages: int,
    token_budget: int,
    relative_floor: float,
    semantic_margin: float,
) -> ContextSelection:
    """Pick the passages for the prompt from ``ranked`` (best first)."""
    candidates = list(ranked[:max_passages])
    candidate_tokens = sum(ev.token_count for ev in candidates)
    if not candidates:
        return ContextSelection((), 0, 0, 0)
    lexical_top = max((ev.lexical_score or 0.0) for ev in candidates)
    semantic_scores = [ev.semantic_score for ev in candidates if ev.semantic_score is not None]
    semantic_top = max(semantic_scores) if semantic_scores else None

    chosen: list[RetrievedEvidence] = []
    tokens = 0
    dropped: dict[str, int] = {}
    for evidence in candidates:
        if len(chosen) < min_passages:
            chosen.append(evidence)
            tokens += evidence.token_count
            continue
        if not _is_strong(
            evidence,
            lexical_top=lexical_top,
            semantic_top=semantic_top,
            relative_floor=relative_floor,
            semantic_margin=semantic_margin,
        ):
            dropped["weak_relative_match"] = dropped.get("weak_relative_match", 0) + 1
            continue
        if tokens + evidence.token_count > token_budget:
            dropped["token_budget"] = dropped.get("token_budget", 0) + 1
            continue
        chosen.append(evidence)
        tokens += evidence.token_count
    return ContextSelection(tuple(chosen), len(candidates), tokens, candidate_tokens, dropped)


def configured_context(ranked: Sequence[RetrievedEvidence], *, max_passages: int) -> ContextSelection:
    from app.core.config import settings

    if settings.qa_context_strategy == "fixed":
        return fixed_context(ranked, max_passages=max_passages)
    return select_context(
        ranked,
        max_passages=max_passages,
        min_passages=settings.qa_context_min_passages,
        token_budget=settings.qa_context_token_budget,
        relative_floor=settings.qa_context_relative_floor,
        semantic_margin=settings.qa_context_semantic_margin,
    )


def fixed_context(ranked: Sequence[RetrievedEvidence], *, max_passages: int) -> ContextSelection:
    """The pre-stabilization behaviour (all of the top ``max_passages``), for comparison."""
    chosen = tuple(ranked[:max_passages])
    tokens = sum(ev.token_count for ev in chosen)
    return ContextSelection(chosen, len(chosen), tokens, tokens, {}, strategy="fixed")
