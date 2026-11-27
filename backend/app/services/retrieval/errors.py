"""Domain errors for lexical, semantic and hybrid evidence retrieval."""

from __future__ import annotations


class RetrievalError(Exception):
    """Base error for evidence retrieval."""


class InvalidQueryError(RetrievalError, ValueError):
    """Raised when the search query, scope shape or ranking parameters are invalid."""


class DocumentScopeError(RetrievalError):
    """Raised when scoped documents are missing, unprocessed or require reprocessing."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 409,
        missing_document_ids: tuple[str, ...] = (),
        unready_document_ids: tuple[str, ...] = (),
    ) -> None:
        self.status_code = status_code
        self.missing_document_ids = missing_document_ids
        self.unready_document_ids = unready_document_ids
        super().__init__(message)


class SemanticUnavailableError(RetrievalError):
    """Semantic retrieval could not run (unconfigured, missing index or error)."""
