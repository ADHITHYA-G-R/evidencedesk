"""Pre-retrieval document scope resolution and eligibility checks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.document import Document, DocumentStatus
from app.services.access import Principal, accessible_documents_clause, can_access_document
from app.services.retrieval.errors import DocumentScopeError, InvalidQueryError


@dataclass(frozen=True, slots=True)
class ScopedCorpus:
    """Validated retrieval target documents."""

    documents_by_id: dict[str, Document]
    eligible_document_ids: tuple[str, ...]
    excluded_legacy_document_ids: tuple[str, ...]


def resolve_retrieval_scope(
    session: Session,
    document_ids: Sequence[str] | None = None,
    *,
    principal: Principal | None = None,
) -> ScopedCorpus:
    """Resolve and enforce eligible processed documents BEFORE retrieval runs.

    ``principal`` restricts the corpus to documents that caller may access;
    explicitly requested documents outside that set are reported as not found.
    ``None`` is reserved for trusted internal callers (all API routes pass one).
    """
    if document_ids is not None:
        seen: list[str] = []
        seen_set: set[str] = set()
        for raw_id in document_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise InvalidQueryError("Document IDs must be non-empty strings.")
            cleaned = raw_id.strip()
            if cleaned not in seen_set:
                seen_set.add(cleaned)
                seen.append(cleaned)
        if not seen:
            raise InvalidQueryError(
                "document_ids cannot be an empty list when provided; omit it to search all processed documents."
            )

        rows = session.scalars(select(Document).where(Document.id.in_(seen))).all()
        by_id = {
            doc.id: doc
            for doc in rows
            if principal is None or can_access_document(principal, doc)
        }
        missing = tuple(doc_id for doc_id in seen if doc_id not in by_id)
        if missing:
            raise DocumentScopeError(
                f"Requested document(s) not found: {', '.join(missing)}.",
                status_code=404,
                missing_document_ids=missing,
            )

        unready: list[str] = []
        reasons: list[str] = []
        for doc_id in seen:
            doc = by_id[doc_id]
            if doc.status != DocumentStatus.PROCESSED:
                unready.append(doc_id)
                reasons.append(f"{doc.filename} (status={doc.status.value})")
            elif doc.requires_reprocessing:
                unready.append(doc_id)
                reasons.append(f"{doc.filename} (legacy provenance: reprocessing required)")

        if unready:
            raise DocumentScopeError(
                "All scoped documents must be processed with current provenance before "
                f"retrieval: {'; '.join(reasons)}.",
                status_code=409,
                unready_document_ids=tuple(unready),
            )

        return ScopedCorpus(
            documents_by_id=by_id,
            eligible_document_ids=tuple(seen),
            excluded_legacy_document_ids=(),
        )

    # Unscoped query: every accessible, verified processed document.
    stmt = select(Document).order_by(Document.id)
    if principal is not None:
        stmt = stmt.where(accessible_documents_clause(principal))
    all_docs = session.scalars(stmt).all()
    eligible: list[str] = []
    legacy: list[str] = []
    by_id: dict[str, Document] = {}
    for doc in all_docs:
        if doc.status == DocumentStatus.PROCESSED:
            if doc.has_universal_provenance:
                eligible.append(doc.id)
                by_id[doc.id] = doc
            else:
                legacy.append(doc.id)

    if not eligible:
        if legacy:
            raise DocumentScopeError(
                "Processed documents use a legacy schema without verified provenance "
                "and must be reprocessed before retrieval.",
                status_code=409,
                unready_document_ids=tuple(legacy),
            )
        raise DocumentScopeError(
            "No processed documents are available for retrieval. Upload and process "
            "at least one document first.",
            status_code=409,
        )

    return ScopedCorpus(
        documents_by_id=by_id,
        eligible_document_ids=tuple(eligible),
        excluded_legacy_document_ids=tuple(legacy),
    )
