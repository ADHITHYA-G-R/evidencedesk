"""Investigation persistence: questions, analysis runs, findings and evidence snapshots.

Visibility: an investigation is visible to its creator and to administrators.
Evidence shown inside an investigation is additionally re-checked against the
current document access rules when read; passages from documents the reader can
no longer access are redacted.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.db.models.investigation import (
    REVIEW_STATUSES,
    EvidenceSnapshot,
    Investigation,
    InvestigationEntry,
    InvestigationFinding,
)
from app.services.access import Principal, can_access_document
from app.services.extraction import serialize_section, serialize_versioned_locator
from app.services.investigation_analysis import AnalysisResult, EvidenceRef, analyze_documents
from app.services.qa import GroundedQAResult, answer_question
from app.services.retrieval import RetrievedEvidence


class InvestigationNotFoundError(Exception):
    pass


class InvestigationValidationError(Exception):
    pass


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


def can_view_investigation(principal: Principal, investigation: Investigation) -> bool:
    if principal.is_admin:
        return True
    return principal.user_id is not None and investigation.created_by_user_id == principal.user_id


def visible_investigations_clause(principal: Principal):  # noqa: ANN201
    if principal.is_admin:
        return None
    if principal.user_id is None:
        return Investigation.id.is_(None)
    return Investigation.created_by_user_id == principal.user_id


def get_investigation(session: Session, principal: Principal, investigation_id: str) -> Investigation:
    investigation = session.get(Investigation, investigation_id)
    if investigation is None or not can_view_investigation(principal, investigation):
        raise InvestigationNotFoundError(f"Investigation '{investigation_id}' was not found.")
    return investigation


def _clean_document_ids(
    session: Session, principal: Principal, document_ids: Sequence[str] | None
) -> list[str]:
    if not document_ids:
        return []
    cleaned = list(dict.fromkeys(d.strip() for d in document_ids if isinstance(d, str) and d.strip()))
    rows = session.scalars(select(Document).where(Document.id.in_(cleaned))).all()
    accessible = {doc.id for doc in rows if can_access_document(principal, doc)}
    missing = [d for d in cleaned if d not in accessible]
    if missing:
        raise InvestigationValidationError(f"Document(s) not found: {', '.join(missing)}.")
    return cleaned


def create_investigation(
    session: Session,
    principal: Principal,
    *,
    title: str,
    description: str | None,
    document_ids: Sequence[str] | None,
) -> Investigation:
    title = title.strip()
    if not title:
        raise InvestigationValidationError("A title is required.")
    scope = _clean_document_ids(session, principal, document_ids)
    investigation = Investigation(
        id=str(uuid.uuid4()),
        title=title[:200],
        description=(description or "").strip() or None,
        created_by_user_id=principal.user_id,
        scope_document_ids_json=_dumps(scope),
    )
    session.add(investigation)
    session.commit()
    session.refresh(investigation)
    return investigation


def update_investigation(
    session: Session,
    principal: Principal,
    investigation_id: str,
    *,
    title: str | None = None,
    description: str | None = None,
    document_ids: Sequence[str] | None = None,
) -> Investigation:
    investigation = get_investigation(session, principal, investigation_id)
    if title is not None:
        if not title.strip():
            raise InvestigationValidationError("A title is required.")
        investigation.title = title.strip()[:200]
    if description is not None:
        investigation.description = description.strip() or None
    if document_ids is not None:
        investigation.scope_document_ids_json = _dumps(
            _clean_document_ids(session, principal, document_ids)
        )
    session.commit()
    session.refresh(investigation)
    return investigation


def delete_investigation(session: Session, principal: Principal, investigation_id: str) -> None:
    investigation = get_investigation(session, principal, investigation_id)
    session.delete(investigation)
    session.commit()


def investigation_scope(investigation: Investigation) -> list[str]:
    return list(_loads(investigation.scope_document_ids_json, []))


def _effective_scope(
    session: Session,
    principal: Principal,
    investigation: Investigation,
    document_ids: Sequence[str] | None,
) -> list[str] | None:
    if document_ids:
        return _clean_document_ids(session, principal, document_ids)
    scope = investigation_scope(investigation)
    return scope or None


# --------------------------------------------------------------------------- snapshots


@dataclass(frozen=True, slots=True)
class _DocumentIdentity:
    filename: str
    sha256: str
    document_format: str | None
    processing_signature: str | None


def _document_identities(
    session: Session, evidences: Sequence[RetrievedEvidence]
) -> dict[str, _DocumentIdentity]:
    doc_ids = {ev.document_id for ev in evidences}
    if not doc_ids:
        return {}
    docs = session.scalars(select(Document).where(Document.id.in_(doc_ids))).all()
    chunk_ids = {ev.chunk_id for ev in evidences}
    live_chunks = {
        row[0]: row[1]
        for row in session.execute(
            select(DocumentChunk.id, DocumentChunk.text).where(DocumentChunk.id.in_(chunk_ids))
        ).all()
    }
    # A signature is recorded only if every cited chunk of that document still
    # exists with the same text, i.e. it was not reprocessed after retrieval.
    stale_docs = {
        ev.document_id for ev in evidences if live_chunks.get(ev.chunk_id) != ev.text
    }
    return {
        doc.id: _DocumentIdentity(
            filename=doc.filename,
            sha256=doc.sha256,
            document_format=doc.document_format,
            processing_signature=None if doc.id in stale_docs else doc.processing_signature(),
        )
        for doc in docs
    }


def _snapshot(
    *,
    investigation_id: str,
    entry_id: str | None,
    finding_id: str | None,
    role: str,
    label: str,
    position: int,
    evidence: RetrievedEvidence,
    identity: _DocumentIdentity | None,
    quote: str | None,
    quote_status: str | None,
) -> EvidenceSnapshot:
    return EvidenceSnapshot(
        id=str(uuid.uuid4()),
        investigation_id=investigation_id,
        entry_id=entry_id,
        finding_id=finding_id,
        role=role,
        evidence_label=label,
        position=position,
        document_id=evidence.document_id,
        document_filename=identity.filename if identity else evidence.filename,
        document_sha256=identity.sha256 if identity else "",
        document_format=identity.document_format if identity else None,
        processing_signature=identity.processing_signature if identity else None,
        chunk_id=evidence.chunk_id,
        chunk_index=evidence.chunk_index,
        block_index=evidence.block_index,
        char_start=evidence.char_start,
        char_end=evidence.char_end,
        locator_json=serialize_versioned_locator(evidence.locator),
        location_label=evidence.locator.describe()[:255],
        section_json=serialize_section(evidence.section),
        content_type=evidence.content_type.value,
        excerpt=evidence.text,
        excerpt_sha256=hashlib.sha256(evidence.text.encode("utf-8")).hexdigest(),
        quote=quote,
        quote_status=quote_status,
    )


# --------------------------------------------------------------------------- questions


def ask_question(
    session: Session,
    principal: Principal,
    investigation_id: str,
    *,
    question: str,
    document_ids: Sequence[str] | None = None,
    top_k: int | None = None,
    llm_provider=None,  # noqa: ANN001 - test seam
    embedding_provider=None,  # noqa: ANN001 - test seam
) -> InvestigationEntry:
    investigation = get_investigation(session, principal, investigation_id)
    scope = _effective_scope(session, principal, investigation, document_ids)
    result: GroundedQAResult = answer_question(
        session,
        question,
        document_ids=scope,
        top_k=top_k,
        principal=principal,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
    )
    return _persist_qa_entry(session, principal, investigation, result)


def _persist_qa_entry(
    session: Session,
    principal: Principal,
    investigation: Investigation,
    result: GroundedQAResult,
) -> InvestigationEntry:
    entry = InvestigationEntry(
        id=str(uuid.uuid4()),
        investigation_id=investigation.id,
        kind="question",
        question=result.question,
        answer=result.answer,
        answer_status=result.answer_status,
        uncertainty_json=_dumps([result.uncertainty_or_gaps] if result.uncertainty_or_gaps else []),
        warnings_json=_dumps(list(result.warnings)),
        verification_json=_dumps(
            {
                "quote_checks": [
                    {
                        "evidence_id": q.evidence_id,
                        "quote": q.quote,
                        "status": q.status,
                        "verified": q.verified,
                    }
                    for q in result.quote_checks
                ],
                "claim_checks": [
                    {
                        "claim_text": c.claim_text,
                        "supported": c.supported,
                        "matched_evidence_ids": list(c.matched_evidence_ids),
                        "unmatched_anchors": list(c.unmatched_anchors),
                        "warning": c.warning,
                    }
                    for c in result.claim_checks
                ],
                "rejected_evidence_ids": list(result.rejected_evidence_ids),
                "limitations": result.verification_limitations,
            }
        ),
        coverage_json=_dumps(
            {
                "excluded_legacy_document_ids": list(result.excluded_legacy_document_ids),
                **({"provider_usage": result.llm_usage} if result.llm_usage else {}),
            }
        ),
        verification_passed=result.verification_passed,
        retrieval_mode=result.retrieval_mode.value,
        llm_provider=result.llm_identity.provider if result.llm_identity else None,
        llm_model=result.llm_identity.model_name if result.llm_identity else None,
        scope_document_ids_json=_dumps(list(result.scoped_document_ids)),
        created_by_user_id=principal.user_id,
    )
    session.add(entry)
    # No ORM relationships are declared, so parents are flushed before children.
    session.flush()

    evidences = [
        RetrievedEvidence(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            filename=c.filename,
            chunk_index=-1,
            block_index=c.block_index,
            char_start=c.char_start,
            char_end=c.char_end,
            text=c.excerpt,
            token_count=0,
            locator=c.locator,
            section=c.section,
            content_type=c.content_type,
            retrieval_channels=c.retrieval_channels,
            lexical_rank=None,
            lexical_score=c.lexical_score,
            semantic_rank=None,
            semantic_score=c.semantic_score,
            rrf_score=c.rrf_score,
        )
        for c in result.citations
    ]
    identities = _document_identities(session, evidences)
    verified_quotes: dict[str, tuple[str, str]] = {}
    for check in result.quote_checks:
        if check.verified and check.evidence_id not in verified_quotes:
            verified_quotes[check.evidence_id] = (check.quote, check.status)
    for position, (citation, evidence) in enumerate(zip(result.citations, evidences)):
        quote, quote_status = verified_quotes.get(citation.evidence_id, (None, None))
        snapshot = _snapshot(
            investigation_id=investigation.id,
            entry_id=entry.id,
            finding_id=None,
            role="citation",
            label=citation.evidence_id,
            position=position,
            evidence=evidence,
            identity=identities.get(evidence.document_id),
            quote=quote,
            quote_status=quote_status,
        )
        snapshot.chunk_index = None
        session.add(snapshot)
    investigation.updated_at = datetime.now(timezone.utc)
    session.commit()
    session.refresh(entry)
    return entry


# --------------------------------------------------------------------------- analysis


def run_analysis(
    session: Session,
    principal: Principal,
    investigation_id: str,
    *,
    document_ids: Sequence[str] | None = None,
    focus: str | None = None,
    llm_provider=None,  # noqa: ANN001 - test seam
    embedding_provider=None,  # noqa: ANN001 - test seam
) -> InvestigationEntry:
    investigation = get_investigation(session, principal, investigation_id)
    scope = _effective_scope(session, principal, investigation, document_ids)
    focus_text = (focus or "").strip() or None
    result: AnalysisResult = analyze_documents(
        session,
        document_ids=scope,
        principal=principal,
        focus=focus_text,
        llm_provider=llm_provider,
        embedding_provider=embedding_provider,
    )
    investigation = get_investigation(session, principal, investigation_id)
    entry = InvestigationEntry(
        id=str(uuid.uuid4()),
        investigation_id=investigation.id,
        kind="analysis",
        question=focus_text or "Proactive document analysis",
        answer=result.summary,
        answer_status="analysis_complete",
        uncertainty_json=_dumps([result.coverage["statement"]]),
        warnings_json=_dumps(list(result.warnings)),
        verification_json=_dumps({"rejected_findings": list(result.rejected)}),
        coverage_json=_dumps(result.coverage),
        verification_passed=all(f.verification_passed for f in result.findings),
        retrieval_mode=None if result.retrieval_mode is None else result.retrieval_mode.value,
        llm_provider=result.llm_identity.provider if result.llm_identity else None,
        llm_model=result.llm_identity.model_name if result.llm_identity else None,
        scope_document_ids_json=_dumps(list(result.scoped_document_ids)),
        created_by_user_id=principal.user_id,
    )
    session.add(entry)
    session.flush()
    identities = _document_identities(session, list(result.evidence_by_id.values()))

    def add_refs(finding_id: str, refs: list[EvidenceRef], role: str) -> None:
        for position, ref in enumerate(refs):
            evidence = result.evidence_by_id[ref.evidence_id]
            session.add(
                _snapshot(
                    investigation_id=investigation.id,
                    entry_id=entry.id,
                    finding_id=finding_id,
                    role=role,
                    label=ref.evidence_id,
                    position=position,
                    evidence=evidence,
                    identity=identities.get(evidence.document_id),
                    quote=ref.quote,
                    quote_status=ref.status,
                )
            )

    for finding in result.findings:
        row = InvestigationFinding(
            id=str(uuid.uuid4()),
            investigation_id=investigation.id,
            entry_id=entry.id,
            title=finding.title,
            category=finding.category,
            severity=finding.severity,
            finding_status=finding.finding_status,
            explanation=finding.explanation,
            uncertainty=finding.uncertainty,
            recommended_action=finding.recommended_action,
            verification_passed=finding.verification_passed,
            warnings_json=_dumps(finding.warnings),
            review_status="open",
        )
        session.add(row)
        session.flush()
        add_refs(row.id, finding.supporting, "supporting")
        add_refs(row.id, finding.contradicting, "contradicting")
    investigation.updated_at = datetime.now(timezone.utc)
    session.commit()
    session.refresh(entry)
    return entry


def update_finding_review(
    session: Session,
    principal: Principal,
    investigation_id: str,
    finding_id: str,
    *,
    review_status: str,
    review_note: str | None,
) -> InvestigationFinding:
    get_investigation(session, principal, investigation_id)
    finding = session.get(InvestigationFinding, finding_id)
    if finding is None or finding.investigation_id != investigation_id:
        raise InvestigationNotFoundError(f"Finding '{finding_id}' was not found.")
    if review_status not in REVIEW_STATUSES:
        raise InvestigationValidationError(
            f"review_status must be one of: {', '.join(REVIEW_STATUSES)}."
        )
    finding.review_status = review_status
    finding.review_note = (review_note or "").strip() or None
    session.commit()
    session.refresh(finding)
    return finding


# --------------------------------------------------------------------------- reading


@dataclass(frozen=True, slots=True)
class SnapshotView:
    snapshot: EvidenceSnapshot
    availability: str  # current | document_reprocessed | document_deleted | access_restricted
    redacted: bool


def resolve_snapshot_views(
    session: Session, principal: Principal, snapshots: Sequence[EvidenceSnapshot]
) -> list[SnapshotView]:
    doc_ids = {s.document_id for s in snapshots}
    docs = (
        {d.id: d for d in session.scalars(select(Document).where(Document.id.in_(doc_ids))).all()}
        if doc_ids
        else {}
    )
    chunk_ids = {s.chunk_id for s in snapshots if s.chunk_id}
    live_chunks = (
        {
            row[0]: row[1]
            for row in session.execute(
                select(DocumentChunk.id, DocumentChunk.text).where(DocumentChunk.id.in_(chunk_ids))
            ).all()
        }
        if chunk_ids
        else {}
    )
    views: list[SnapshotView] = []
    for snap in snapshots:
        doc = docs.get(snap.document_id)
        if doc is None:
            views.append(SnapshotView(snap, "document_deleted", False))
        elif not can_access_document(principal, doc):
            views.append(SnapshotView(snap, "access_restricted", True))
        elif snap.chunk_id and live_chunks.get(snap.chunk_id) == snap.excerpt and (
            snap.processing_signature is None
            or snap.processing_signature == doc.processing_signature()
        ):
            views.append(SnapshotView(snap, "current", False))
        else:
            views.append(SnapshotView(snap, "document_reprocessed", False))
    return views


def list_investigations(session: Session, principal: Principal) -> list[tuple[Investigation, dict[str, int]]]:
    stmt = select(Investigation).order_by(Investigation.updated_at.desc(), Investigation.id)
    clause = visible_investigations_clause(principal)
    if clause is not None:
        stmt = stmt.where(clause)
    investigations = list(session.scalars(stmt).all())
    if not investigations:
        return []
    ids = [i.id for i in investigations]
    entry_counts = dict(
        session.execute(
            select(InvestigationEntry.investigation_id, func.count(InvestigationEntry.id))
            .where(InvestigationEntry.investigation_id.in_(ids))
            .group_by(InvestigationEntry.investigation_id)
        ).all()
    )
    finding_counts = dict(
        session.execute(
            select(InvestigationFinding.investigation_id, func.count(InvestigationFinding.id))
            .where(InvestigationFinding.investigation_id.in_(ids))
            .group_by(InvestigationFinding.investigation_id)
        ).all()
    )
    open_counts = dict(
        session.execute(
            select(InvestigationFinding.investigation_id, func.count(InvestigationFinding.id))
            .where(
                InvestigationFinding.investigation_id.in_(ids),
                InvestigationFinding.review_status == "open",
            )
            .group_by(InvestigationFinding.investigation_id)
        ).all()
    )
    return [
        (
            inv,
            {
                "entries": int(entry_counts.get(inv.id, 0)),
                "findings": int(finding_counts.get(inv.id, 0)),
                "open_findings": int(open_counts.get(inv.id, 0)),
            },
        )
        for inv in investigations
    ]


@dataclass(frozen=True, slots=True)
class InvestigationDetail:
    investigation: Investigation
    entries: list[InvestigationEntry]
    findings: list[InvestigationFinding]
    snapshots_by_entry: dict[str, list[SnapshotView]]
    snapshots_by_finding: dict[str, list[SnapshotView]]
    scope_documents: list[tuple[str, str | None, str]]  # id, filename|None, availability


def load_investigation_detail(
    session: Session, principal: Principal, investigation_id: str
) -> InvestigationDetail:
    investigation = get_investigation(session, principal, investigation_id)
    entries = list(
        session.scalars(
            select(InvestigationEntry)
            .where(InvestigationEntry.investigation_id == investigation.id)
            .order_by(InvestigationEntry.created_at, InvestigationEntry.id)
        ).all()
    )
    findings = list(
        session.scalars(
            select(InvestigationFinding)
            .where(InvestigationFinding.investigation_id == investigation.id)
            .order_by(InvestigationFinding.created_at, InvestigationFinding.id)
        ).all()
    )
    snapshots = list(
        session.scalars(
            select(EvidenceSnapshot)
            .where(EvidenceSnapshot.investigation_id == investigation.id)
            .order_by(EvidenceSnapshot.role, EvidenceSnapshot.position)
        ).all()
    )
    views = resolve_snapshot_views(session, principal, snapshots)
    by_entry: dict[str, list[SnapshotView]] = {}
    by_finding: dict[str, list[SnapshotView]] = {}
    for view in views:
        if view.snapshot.finding_id:
            by_finding.setdefault(view.snapshot.finding_id, []).append(view)
        elif view.snapshot.entry_id:
            by_entry.setdefault(view.snapshot.entry_id, []).append(view)

    scope_ids = investigation_scope(investigation)
    docs = (
        {d.id: d for d in session.scalars(select(Document).where(Document.id.in_(scope_ids))).all()}
        if scope_ids
        else {}
    )
    scope_documents: list[tuple[str, str | None, str]] = []
    for doc_id in scope_ids:
        doc = docs.get(doc_id)
        if doc is None:
            scope_documents.append((doc_id, None, "document_deleted"))
        elif not can_access_document(principal, doc):
            scope_documents.append((doc_id, None, "access_restricted"))
        else:
            scope_documents.append((doc_id, doc.filename, doc.status.value))
    return InvestigationDetail(
        investigation=investigation,
        entries=entries,
        findings=findings,
        snapshots_by_entry=by_entry,
        snapshots_by_finding=by_finding,
        scope_documents=scope_documents,
    )


def list_findings(
    session: Session,
    principal: Principal,
    *,
    severity: str | None = None,
    category: str | None = None,
    review_status: str | None = None,
    limit: int = 200,
) -> list[tuple[InvestigationFinding, Investigation, list[SnapshotView]]]:
    stmt = (
        select(InvestigationFinding, Investigation)
        .join(Investigation, Investigation.id == InvestigationFinding.investigation_id)
        .order_by(InvestigationFinding.created_at.desc(), InvestigationFinding.id)
        .limit(limit)
    )
    clause = visible_investigations_clause(principal)
    if clause is not None:
        stmt = stmt.where(clause)
    if severity:
        stmt = stmt.where(InvestigationFinding.severity == severity)
    if category:
        stmt = stmt.where(InvestigationFinding.category == category)
    if review_status:
        stmt = stmt.where(InvestigationFinding.review_status == review_status)
    rows = session.execute(stmt).all()
    finding_ids = [row[0].id for row in rows]
    snapshots = (
        list(
            session.scalars(
                select(EvidenceSnapshot)
                .where(EvidenceSnapshot.finding_id.in_(finding_ids))
                .order_by(EvidenceSnapshot.role, EvidenceSnapshot.position)
            ).all()
        )
        if finding_ids
        else []
    )
    views = resolve_snapshot_views(session, principal, snapshots)
    by_finding: dict[str, list[SnapshotView]] = {}
    for view in views:
        by_finding.setdefault(view.snapshot.finding_id or "", []).append(view)
    return [(row[0], row[1], by_finding.get(row[0].id, [])) for row in rows]


def loads_list(raw: str | None) -> list[Any]:
    value = _loads(raw, [])
    return value if isinstance(value, list) else []


def loads_dict(raw: str | None) -> dict[str, Any]:
    value = _loads(raw, {})
    return value if isinstance(value, dict) else {}
