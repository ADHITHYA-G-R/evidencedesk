"""SQLite-backed dense vector persistence and cosine-similarity retrieval."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document, DocumentStatus
from app.db.models.embedding import ChunkEmbedding
from app.services.embeddings import (
    EmbeddingModelIdentity,
    EmbeddingProvider,
    pack_embedding_vector,
    unpack_embedding_vector,
)
from app.services.extraction import (
    BlockContentType,
    deserialize_section,
    deserialize_versioned_locator,
)
from app.services.retrieval.errors import InvalidQueryError, SemanticUnavailableError
from app.services.retrieval.models import RetrievedEvidence


def prepare_chunk_embeddings(
    *,
    document_id: str,
    processing_signature: str,
    chunk_rows: Sequence[DocumentChunk],
    provider: EmbeddingProvider,
) -> list[ChunkEmbedding]:
    """Compute validated ``ChunkEmbedding`` rows outside any long DB write lock."""
    if not chunk_rows:
        return []
    texts = [chunk.text for chunk in chunk_rows]
    vectors = provider.embed_texts(texts)
    if len(vectors) != len(chunk_rows):
        raise SemanticUnavailableError(
            f"Embedding provider returned {len(vectors)} vector(s) for {len(chunk_rows)} chunk(s)."
        )

    identity = provider.identity
    expected_dims = identity.dimensions
    prepared: list[ChunkEmbedding] = []
    for chunk, vec in zip(chunk_rows, vectors, strict=True):
        blob, dims, norm = pack_embedding_vector(vec, expected_dimensions=expected_dims)
        expected_dims = dims
        prepared.append(
            ChunkEmbedding(
                id=str(uuid.uuid4()),
                chunk_id=chunk.id,
                document_id=document_id,
                provider=identity.provider,
                model_name=identity.model_name,
                model_version=identity.model_version,
                dimensions=dims,
                processing_signature=processing_signature,
                embedding_blob=blob,
                l2_norm=norm,
            )
        )
    return prepared


def persist_document_embeddings(
    session: Session,
    *,
    document: Document,
    provider: EmbeddingProvider,
) -> int:
    """Compute and replace persisted embeddings for a processed document.

    Computes embeddings via ``provider`` before opening a write transaction on
    existing rows so no SQLite write lock is held across external API calls.
    """
    if document.status != DocumentStatus.PROCESSED or not document.has_universal_provenance:
        raise ValueError(
            "Document must be processed with universal provenance before embedding."
        )
    signature = document.processing_signature()
    assert signature is not None

    chunks = list(
        session.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index)
        ).all()
    )
    # Release read snapshot before any HTTP/ONNX embedding work.
    session.rollback()

    prepared = prepare_chunk_embeddings(
        document_id=document.id,
        processing_signature=signature,
        chunk_rows=chunks,
        provider=provider,
    )

    identity = provider.identity
    if chunks and prepared:
        refreshed = session.get(Document, document.id)
        if (
            refreshed is None
            or refreshed.status != DocumentStatus.PROCESSED
            or refreshed.processing_signature() != signature
        ):
            raise RuntimeError(
                "Document state or processing version changed while computing embeddings."
            )
        dims = prepared[0].dimensions
        session.execute(
            delete(ChunkEmbedding).where(
                ChunkEmbedding.document_id == document.id,
                ChunkEmbedding.provider == identity.provider,
                ChunkEmbedding.model_name == identity.model_name,
                ChunkEmbedding.model_version == identity.model_version,
                ChunkEmbedding.dimensions == dims,
            )
        )
        for row in prepared:
            session.add(row)
        session.commit()
    return len(prepared)


def search_semantic_vectors(
    session: Session,
    query: str,
    *,
    scoped_documents: dict[str, Document],
    provider: EmbeddingProvider,
    top_k: int,
) -> tuple[list[RetrievedEvidence], tuple[str, ...], EmbeddingModelIdentity]:
    """Rank chunks in ``scoped_documents`` by cosine similarity against ``query``."""
    if not isinstance(query, str) or not query.strip():
        raise InvalidQueryError("Query text must be a non-empty string.")
    if top_k < 1:
        raise InvalidQueryError("top_k must be >= 1.")
    if not scoped_documents:
        return [], (), provider.identity

    query_vecs = provider.embed_texts([query])
    if len(query_vecs) != 1:
        raise SemanticUnavailableError("Embedding provider failed to return a query vector.")

    identity = provider.identity
    _, query_dims, query_norm = pack_embedding_vector(
        query_vecs[0],
        expected_dimensions=identity.dimensions,
    )
    resolved_identity = EmbeddingModelIdentity(
        provider=identity.provider,
        model_name=identity.model_name,
        model_version=identity.model_version,
        dimensions=query_dims,
    )
    query_unit = np.asarray(query_vecs[0], dtype=np.float32) / float(query_norm)

    doc_ids = list(scoped_documents.keys())
    rows = session.execute(
        select(ChunkEmbedding, DocumentChunk, Document)
        .join(DocumentChunk, ChunkEmbedding.chunk_id == DocumentChunk.id)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(
            Document.id.in_(doc_ids),
            Document.status == DocumentStatus.PROCESSED,
            Document.provenance_version.is_not(None),
            DocumentChunk.locator_json.is_not(None),
            ChunkEmbedding.provider == resolved_identity.provider,
            ChunkEmbedding.model_name == resolved_identity.model_name,
            ChunkEmbedding.model_version == resolved_identity.model_version,
            ChunkEmbedding.dimensions == query_dims,
        )
    ).all()

    # Keep only embeddings whose processing_signature matches the current document state.
    valid_rows = []
    covered_docs: set[str] = set()
    for emb, chunk, doc in rows:
        expected_sig = doc.processing_signature()
        if expected_sig is not None and emb.processing_signature == expected_sig:
            valid_rows.append((emb, chunk, doc))
            covered_docs.add(doc.id)

    if not valid_rows:
        raise SemanticUnavailableError(
            f"No embeddings indexed for model '{resolved_identity.provider}:"
            f"{resolved_identity.model_name}' (v={resolved_identity.model_version}, "
            f"dim={query_dims}) across the scoped documents."
        )

    # Check if any scoped non-empty document is missing embeddings for this model/signature.
    chunk_counts = dict(
        session.execute(
            select(DocumentChunk.document_id, func.count(DocumentChunk.id))
            .where(DocumentChunk.document_id.in_(doc_ids))
            .group_by(DocumentChunk.document_id)
        ).all()
    )
    missing_docs = tuple(
        doc_id
        for doc_id in doc_ids
        if chunk_counts.get(doc_id, 0) > 0 and doc_id not in covered_docs
    )

    scored: list[tuple[float, str, int, ChunkEmbedding, DocumentChunk, Document]] = []
    for emb, chunk, doc in valid_rows:
        vec = unpack_embedding_vector(emb.embedding_blob, dimensions=query_dims)
        cosine = float(np.dot(vec, query_unit) / emb.l2_norm)
        scored.append((cosine, doc.id, chunk.chunk_index, emb, chunk, doc))

    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    top_scored = scored[:top_k]

    evidences: list[RetrievedEvidence] = []
    for rank, (cosine, _doc_id, _chunk_idx, _emb, chunk, doc) in enumerate(
        top_scored,
        start=1,
    ):
        assert chunk.block_index is not None
        assert chunk.char_start is not None
        assert chunk.char_end is not None
        assert chunk.locator_json is not None
        assert chunk.content_type is not None
        evidences.append(
            RetrievedEvidence(
                chunk_id=chunk.id,
                document_id=doc.id,
                filename=doc.filename,
                chunk_index=chunk.chunk_index,
                block_index=chunk.block_index,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                text=chunk.text,
                token_count=chunk.token_count,
                locator=deserialize_versioned_locator(chunk.locator_json),
                section=deserialize_section(chunk.section_json),
                content_type=BlockContentType(chunk.content_type),
                retrieval_channels=("semantic",),
                lexical_rank=None,
                lexical_score=None,
                semantic_rank=rank,
                semantic_score=cosine,
                rrf_score=0.0,
            )
        )
    return evidences, missing_docs, resolved_identity
