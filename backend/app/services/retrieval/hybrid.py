"""Hybrid retrieval combining lexical FTS5 BM25 and dense cosine similarity via RRF."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.access import Principal
from app.services.embeddings import EmbeddingError, EmbeddingProvider
from app.services.retrieval.errors import InvalidQueryError, SemanticUnavailableError
from app.services.retrieval.lexical import search_lexical_fts5
from app.services.retrieval.models import (
    RetrievalMode,
    RetrievalResult,
    RetrievedEvidence,
    evidence_tie_break_key,
)
from app.services.retrieval.scope import resolve_retrieval_scope
from app.services.retrieval.semantic import search_semantic_vectors


def _apply_diversity_and_limit(
    ranked: list[RetrievedEvidence],
    *,
    top_k: int,
    max_per_document: int,
) -> list[RetrievedEvidence]:
    """Two-pass selection honoring cross-document diversity without starving recall."""
    if max_per_document <= 0 or len(ranked) <= top_k:
        return ranked[:top_k]

    chosen: list[RetrievedEvidence] = []
    chosen_ids: set[str] = set()
    counts_by_doc: dict[str, int] = {}

    for item in ranked:
        if len(chosen) >= top_k:
            break
        doc_count = counts_by_doc.get(item.document_id, 0)
        if doc_count < max_per_document:
            chosen.append(item)
            chosen_ids.add(item.chunk_id)
            counts_by_doc[item.document_id] = doc_count + 1

    if len(chosen) < top_k:
        for item in ranked:
            if len(chosen) >= top_k:
                break
            if item.chunk_id not in chosen_ids:
                chosen.append(item)
                chosen_ids.add(item.chunk_id)

    return chosen


def retrieve_evidence(
    session: Session,
    query: str,
    *,
    document_ids: Sequence[str] | None = None,
    top_k: int | None = None,
    lexical_top_k: int | None = None,
    semantic_top_k: int | None = None,
    rrf_k: int | None = None,
    max_chunks_per_document: int | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    principal: Principal | None = None,
) -> RetrievalResult:
    """Retrieve provenance-verified chunks using Hybrid RRF or explicit lexical-only fallback."""
    resolved_top_k = settings.retrieval_default_top_k if top_k is None else top_k
    resolved_lex_k = (
        settings.retrieval_lexical_top_k if lexical_top_k is None else lexical_top_k
    )
    resolved_sem_k = (
        settings.retrieval_semantic_top_k if semantic_top_k is None else semantic_top_k
    )
    resolved_rrf_k = settings.retrieval_rrf_k if rrf_k is None else rrf_k
    resolved_max_per_doc = (
        settings.retrieval_max_chunks_per_document
        if max_chunks_per_document is None
        else max_chunks_per_document
    )

    if resolved_top_k < 1 or resolved_rrf_k < 1:
        raise InvalidQueryError("top_k and rrf_k must be >= 1.")
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("Query text must be a non-empty string.")

    # Scope resolution happens BEFORE any lexical or external embedding lookup.
    scoped = resolve_retrieval_scope(session, document_ids, principal=principal)
    warnings: list[str] = []
    if scoped.excluded_legacy_document_ids:
        warnings.append(
            f"{len(scoped.excluded_legacy_document_ids)} legacy processed document(s) "
            "lack universal provenance and were excluded until reprocessed."
        )

    lexical_hits = search_lexical_fts5(
        session,
        query,
        scoped_document_ids=scoped.eligible_document_ids,
        top_k=max(resolved_lex_k, resolved_top_k),
    )

    semantic_hits: list[RetrievedEvidence] = []
    semantic_ok = False
    emb_provider_name: str | None = None
    emb_model_name: str | None = None

    if embedding_provider is None:
        warnings.append(
            "Semantic retrieval is unconfigured; executed lexical-only BM25 retrieval."
        )
    else:
        try:
            semantic_hits, partial_missing_docs, emb_identity = search_semantic_vectors(
                session,
                query,
                scoped_documents=scoped.documents_by_id,
                provider=embedding_provider,
                top_k=max(resolved_sem_k, resolved_top_k),
            )
            semantic_ok = True
            emb_provider_name = emb_identity.provider
            emb_model_name = emb_identity.model_name
            if partial_missing_docs:
                warnings.append(
                    f"Semantic index covers a subset of scoped documents; "
                    f"{len(partial_missing_docs)} document(s) lacked embeddings for "
                    f"{emb_identity.provider}:{emb_identity.model_name}."
                )
        except (SemanticUnavailableError, EmbeddingError) as exc:
            warnings.append(
                f"Semantic retrieval unavailable ({exc}); executed lexical-only BM25 retrieval."
            )

    if not semantic_ok:
        # Lexical-only fallback: rank purely by lexical BM25 rank.
        fallback_ranked = [
            RetrievedEvidence(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                chunk_index=hit.chunk_index,
                block_index=hit.block_index,
                char_start=hit.char_start,
                char_end=hit.char_end,
                text=hit.text,
                token_count=hit.token_count,
                locator=hit.locator,
                section=hit.section,
                content_type=hit.content_type,
                retrieval_channels=("lexical",),
                lexical_rank=hit.lexical_rank,
                lexical_score=hit.lexical_score,
                semantic_rank=None,
                semantic_score=None,
                rrf_score=(
                    1.0 / (resolved_rrf_k + hit.lexical_rank)
                    if hit.lexical_rank is not None
                    else 0.0
                ),
            )
            for hit in lexical_hits
        ]
        selected = _apply_diversity_and_limit(
            fallback_ranked,
            top_k=resolved_top_k,
            max_per_document=resolved_max_per_doc,
        )
        return RetrievalResult(
            query=query,
            mode=RetrievalMode.LEXICAL_ONLY,
            scoped_document_ids=scoped.eligible_document_ids,
            excluded_legacy_document_ids=scoped.excluded_legacy_document_ids,
            evidences=tuple(selected),
            warnings=tuple(warnings),
        )

    # Reciprocal Rank Fusion (deduplicated by chunk_id).
    by_chunk_lex = {hit.chunk_id: hit for hit in lexical_hits}
    by_chunk_sem = {hit.chunk_id: hit for hit in semantic_hits}
    all_chunk_ids = list(by_chunk_lex) + [c for c in by_chunk_sem if c not in by_chunk_lex]

    fused: list[RetrievedEvidence] = []
    for chunk_id in all_chunk_ids:
        lex = by_chunk_lex.get(chunk_id)
        sem = by_chunk_sem.get(chunk_id)
        base = lex if lex is not None else sem
        assert base is not None
        channels: list[str] = []
        rrf_score = 0.0
        if lex is not None and lex.lexical_rank is not None:
            channels.append("lexical")
            rrf_score += 1.0 / (resolved_rrf_k + lex.lexical_rank)
        if sem is not None and sem.semantic_rank is not None:
            channels.append("semantic")
            rrf_score += 1.0 / (resolved_rrf_k + sem.semantic_rank)

        fused.append(
            RetrievedEvidence(
                chunk_id=base.chunk_id,
                document_id=base.document_id,
                filename=base.filename,
                chunk_index=base.chunk_index,
                block_index=base.block_index,
                char_start=base.char_start,
                char_end=base.char_end,
                text=base.text,
                token_count=base.token_count,
                locator=base.locator,
                section=base.section,
                content_type=base.content_type,
                retrieval_channels=tuple(channels),
                lexical_rank=None if lex is None else lex.lexical_rank,
                lexical_score=None if lex is None else lex.lexical_score,
                semantic_rank=None if sem is None else sem.semantic_rank,
                semantic_score=None if sem is None else sem.semantic_score,
                rrf_score=rrf_score,
            )
        )

    fused.sort(key=lambda item: (-item.rrf_score, *evidence_tie_break_key(item)))
    selected = _apply_diversity_and_limit(
        fused,
        top_k=resolved_top_k,
        max_per_document=resolved_max_per_doc,
    )
    return RetrievalResult(
        query=query,
        mode=RetrievalMode.HYBRID,
        scoped_document_ids=scoped.eligible_document_ids,
        excluded_legacy_document_ids=scoped.excluded_legacy_document_ids,
        evidences=tuple(selected),
        warnings=tuple(warnings),
        embedding_provider=emb_provider_name,
        embedding_model=emb_model_name,
    )
