"""Lexical, semantic and hybrid RRF evidence retrieval."""

from app.services.retrieval.errors import (
    DocumentScopeError,
    InvalidQueryError,
    RetrievalError,
    SemanticUnavailableError,
)
from app.services.retrieval.context import (
    ContextSelection,
    configured_context,
    fixed_context,
    select_context,
)
from app.services.retrieval.hybrid import retrieve_evidence
from app.services.retrieval.lexical import build_safe_fts5_query, search_lexical_fts5
from app.services.retrieval.models import RetrievalMode, RetrievalResult, RetrievedEvidence
from app.services.retrieval.scope import ScopedCorpus, resolve_retrieval_scope
from app.services.retrieval.semantic import (
    persist_document_embeddings,
    prepare_chunk_embeddings,
    search_semantic_vectors,
)

__all__ = [
    "ContextSelection",
    "DocumentScopeError",
    "configured_context",
    "fixed_context",
    "select_context",
    "InvalidQueryError",
    "RetrievalError",
    "RetrievalMode",
    "RetrievalResult",
    "RetrievedEvidence",
    "ScopedCorpus",
    "SemanticUnavailableError",
    "build_safe_fts5_query",
    "persist_document_embeddings",
    "prepare_chunk_embeddings",
    "resolve_retrieval_scope",
    "retrieve_evidence",
    "search_lexical_fts5",
    "search_semantic_vectors",
]
