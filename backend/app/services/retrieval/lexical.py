"""SQLite FTS5 BM25 lexical retrieval over provenance-verified chunks."""

from __future__ import annotations

from collections.abc import Sequence

import regex
from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session

from app.services.extraction import (
    BlockContentType,
    deserialize_section,
    deserialize_versioned_locator,
)
from app.services.retrieval.errors import InvalidQueryError
from app.services.retrieval.models import RetrievedEvidence

_TOKEN_RE = regex.compile(r"[\p{L}\p{N}]+")

# Question-framing stopwords dropped only when meaningful content tokens remain.
# Deliberately keeps investigative polarity & condition words ("not", "no",
# "never", "unless", "except", "only", "without", "before", "after", "pending",
# "deferred", "against", "more", "less", "all", "any").
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "would",
    }
)


def build_safe_fts5_query(query: str) -> str | None:
    """Convert arbitrary user text into a syntax-safe FTS5 ``OR`` query.

    Returns ``None`` if no alphanumeric tokens exist (e.g. pure punctuation).
    Raises ``InvalidQueryError`` if ``query`` is empty/whitespace.
    """
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("Query text must be a non-empty string.")

    raw_tokens = _TOKEN_RE.findall(query.lower())
    if not raw_tokens:
        return None

    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    chosen = filtered if filtered else raw_tokens
    deduped = list(dict.fromkeys(chosen))
    # Quote every token so FTS5 operators (AND/OR/NOT/*/:/^) are safe literals.
    return " OR ".join('"' + token.replace('"', '""') + '"' for token in deduped)


def search_lexical_fts5(
    session: Session,
    query: str,
    *,
    scoped_document_ids: Sequence[str],
    top_k: int,
) -> list[RetrievedEvidence]:
    """Run BM25 lexical retrieval inside ``scoped_document_ids``."""
    if top_k < 1:
        raise InvalidQueryError("top_k must be >= 1.")
    if not scoped_document_ids:
        return []

    match_expr = build_safe_fts5_query(query)
    if match_expr is None:
        return []

    stmt = text(
        """
        SELECT
            c.id,
            c.document_id,
            d.filename,
            c.chunk_index,
            c.block_index,
            c.char_start,
            c.char_end,
            c.text,
            c.token_count,
            c.locator_json,
            c.section_json,
            c.content_type,
            bm25(document_chunks_fts) AS bm25_raw
        FROM document_chunks_fts f
        JOIN document_chunks c ON c.id = f.chunk_id
        JOIN documents d ON d.id = c.document_id
        WHERE document_chunks_fts MATCH :match_expr
          AND d.status = 'processed'
          AND d.provenance_version IS NOT NULL
          AND c.locator_json IS NOT NULL
          AND d.id IN :scoped_ids
        ORDER BY bm25_raw ASC, d.filename ASC, c.chunk_index ASC, c.text ASC, c.id ASC
        LIMIT :limit
        """
    ).bindparams(bindparam("scoped_ids", expanding=True))

    rows = session.execute(
        stmt,
        {
            "match_expr": match_expr,
            "scoped_ids": list(scoped_document_ids),
            "limit": top_k,
        },
    ).fetchall()

    rows = sorted(
        rows, key=lambda row: (row.bm25_raw, row.filename, row.chunk_index, row.text, row.id)
    )
    results: list[RetrievedEvidence] = []
    for rank, row in enumerate(rows, start=1):
        score = max(0.0, float(-row.bm25_raw))
        results.append(
            RetrievedEvidence(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                chunk_index=row.chunk_index,
                block_index=row.block_index,
                char_start=row.char_start,
                char_end=row.char_end,
                text=row.text,
                token_count=row.token_count,
                locator=deserialize_versioned_locator(row.locator_json),
                section=deserialize_section(row.section_json),
                content_type=BlockContentType(row.content_type),
                retrieval_channels=("lexical",),
                lexical_rank=rank,
                lexical_score=score,
                semantic_rank=None,
                semantic_score=None,
                rrf_score=0.0,
            )
        )
    return results
