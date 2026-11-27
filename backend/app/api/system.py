"""System status (no secrets) and dashboard overview built from real records."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.api.deps import get_current_principal
from app.core.config import settings
from app.db.models.document import Document, DocumentStatus
from app.db.models.investigation import (
    FINDING_SEVERITIES,
    Investigation,
    InvestigationFinding,
)
from app.db.session import get_db
from app.schemas.system import (
    FormatInfo,
    OverviewResponse,
    ProviderStatus,
    RecentFinding,
    RecentInvestigation,
    SystemStatusResponse,
)
from app.services.access import Principal, accessible_documents_clause
from app.services.document_formats import SUPPORTED_UPLOAD_FORMATS
from app.services.embeddings import build_embedding_provider
from app.services.investigations import list_investigations, visible_investigations_clause
from app.services.llm import _is_loopback_url, build_llm_provider

router = APIRouter(prefix="/system", tags=["system"])


def _llm_status() -> ProviderStatus:
    mode = (settings.llm_provider or "none").strip().lower()
    if mode in ("", "none", "disabled"):
        return ProviderStatus(configured=False, provider="none")
    try:
        provider = build_llm_provider(settings)
    except Exception as exc:  # noqa: BLE001 - configuration problem reported, never secrets
        return ProviderStatus(configured=False, provider=mode, model=settings.llm_model, error=str(exc))
    if provider is None:
        return ProviderStatus(configured=False, provider="none")
    return ProviderStatus(
        configured=True,
        provider=provider.identity.provider,
        model=provider.identity.model_name,
        endpoint_scope="local" if _is_loopback_url(settings.llm_base_url) else "remote",
    )


def _embedding_status() -> ProviderStatus:
    mode = (settings.embedding_provider or "none").strip().lower()
    if mode in ("", "none", "disabled"):
        return ProviderStatus(configured=False, provider="none")
    try:
        provider = build_embedding_provider(settings)
    except Exception as exc:  # noqa: BLE001
        return ProviderStatus(configured=False, provider=mode, model=settings.embedding_model, error=str(exc))
    if provider is None:
        return ProviderStatus(configured=False, provider="none")
    scope = None
    if mode == "openai_compatible":
        scope = "local" if _is_loopback_url(settings.embedding_base_url) else "remote"
    elif mode == "onnx_local":
        scope = "local"
    return ProviderStatus(
        configured=True,
        provider=provider.identity.provider,
        model=provider.identity.model_name,
        endpoint_scope=scope,
    )


@router.get("/status", response_model=SystemStatusResponse)
def system_status(
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> SystemStatusResponse:
    database_ok = True
    revision: str | None = None
    try:
        database.execute(text("SELECT 1"))
        revision = database.execute(text("SELECT version_num FROM alembic_version")).scalar()
    except Exception:  # noqa: BLE001
        database_ok = revision is not None
    finally:
        database.rollback()
    embeddings = _embedding_status()
    return SystemStatusResponse(
        app_name=settings.app_name,
        app_version=settings.app_version,
        database_ok=database_ok,
        schema_revision=revision,
        authentication="bearer_session",
        llm=_llm_status(),
        embeddings=embeddings,
        retrieval_mode="hybrid" if embeddings.configured else "lexical_only",
        supported_formats=[
            FormatInfo(extension=f".{item.extension}", label=item.label) for item in SUPPORTED_UPLOAD_FORMATS
        ],
        max_upload_bytes=settings.max_upload_bytes,
        investigation_limits={
            "max_queries": settings.investigation_max_queries,
            "max_passages": settings.investigation_max_evidence_chunks,
            "max_findings": settings.investigation_max_findings,
            "max_output_tokens": settings.investigation_llm_max_output_tokens,
        },
        server_time=datetime.now(timezone.utc),
    )


@router.get("/overview", response_model=OverviewResponse)
def overview(
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> OverviewResponse:
    access = accessible_documents_clause(principal)
    documents = database.scalars(select(Document).where(access)).all()
    by_status = {status.value: 0 for status in DocumentStatus}
    by_format: dict[str, int] = {}
    requiring = 0
    for doc in documents:
        by_status[doc.status.value] = by_status.get(doc.status.value, 0) + 1
        fmt = doc.document_format or "pdf"
        by_format[fmt] = by_format.get(fmt, 0) + 1
        if doc.requires_reprocessing:
            requiring += 1

    investigations = list_investigations(database, principal)
    clause = visible_investigations_clause(principal)
    finding_stmt = select(InvestigationFinding, Investigation).join(
        Investigation, Investigation.id == InvestigationFinding.investigation_id
    )
    if clause is not None:
        finding_stmt = finding_stmt.where(clause)
    findings = database.execute(
        finding_stmt.order_by(InvestigationFinding.created_at.desc())
    ).all()
    open_by_severity = {severity: 0 for severity in FINDING_SEVERITIES}
    for finding, _inv in findings:
        if finding.review_status == "open":
            open_by_severity[finding.severity] = open_by_severity.get(finding.severity, 0) + 1

    return OverviewResponse(
        documents_total=len(documents),
        documents_by_status=by_status,
        documents_by_format=by_format,
        documents_requiring_reprocessing=requiring,
        investigations_total=len(investigations),
        findings_total=len(findings),
        open_findings_by_severity=open_by_severity,
        recent_investigations=[
            RecentInvestigation(
                id=inv.id,
                title=inv.title,
                updated_at=inv.updated_at,
                finding_count=counts["findings"],
                open_finding_count=counts["open_findings"],
            )
            for inv, counts in investigations[:6]
        ],
        recent_findings=[
            RecentFinding(
                id=finding.id,
                investigation_id=inv.id,
                investigation_title=inv.title,
                title=finding.title,
                severity=finding.severity,
                finding_status=finding.finding_status,
                review_status=finding.review_status,
                created_at=finding.created_at,
            )
            for finding, inv in findings[:8]
        ],
    )
