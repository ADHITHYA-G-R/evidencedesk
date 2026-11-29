"""Investigations, their question/analysis entries, findings and evidence snapshots.

Evidence is stored as an immutable snapshot (document hash, processing
signature, chunk/block identity, offsets, locator and the exact excerpt) with no
foreign key to documents or chunks, so later reprocessing or deletion can never
silently redirect or invalidate a historical citation. Availability of the
underlying document is computed when a snapshot is read.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

FINDING_CATEGORIES = (
    "logical_inconsistency",
    "conflicting_statements",
    "contractual_discrepancy",
    "missing_evidence",
    "approval_ambiguity",
    "regulatory_review_indicator",
    "date_conflict",
    "amount_conflict",
    "operational_anomaly",
    "financial_anomaly",
)
FINDING_SEVERITIES = ("info", "low", "medium", "high", "critical")
FINDING_STATUSES = (
    "confirmed_contradiction",
    "potential_risk",
    "inference",
    "evidence_gap",
    "contractual_exception",
    "resolved_difference",
    "informational",
)
# Statuses that describe a difference the documents themselves explain; never actionable risks.
NON_RISK_STATUSES = ("contractual_exception", "resolved_difference", "informational")
REVIEW_STATUSES = ("open", "acknowledged", "dismissed")
ENTRY_KINDS = ("question", "analysis")
SNAPSHOT_ROLES = ("citation", "supporting", "contradicting", "qualifying")


def _sql_in(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


class Investigation(Base):
    __tablename__ = "investigations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    scope_document_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class InvestigationEntry(Base):
    __tablename__ = "investigation_entries"
    __table_args__ = (
        CheckConstraint("kind IN ('question', 'analysis')", name="ck_investigation_entries_kind"),
        Index("ix_investigation_entries_investigation", "investigation_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    investigation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    uncertainty_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    verification_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    coverage_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    verification_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    retrieval_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)
    llm_provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    llm_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    scope_document_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class InvestigationFinding(Base):
    __tablename__ = "investigation_findings"
    __table_args__ = (
        CheckConstraint(
            f"severity IN ({_sql_in(FINDING_SEVERITIES)})",
            name="ck_investigation_findings_severity",
        ),
        CheckConstraint(
            f"finding_status IN ({_sql_in(FINDING_STATUSES)})",
            name="ck_investigation_findings_status",
        ),
        CheckConstraint(
            "review_status IN ('open', 'acknowledged', 'dismissed')",
            name="ck_investigation_findings_review_status",
        ),
        Index("ix_investigation_findings_investigation", "investigation_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    investigation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False
    )
    entry_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("investigation_entries.id", ondelete="CASCADE"), nullable=False
    )
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    category: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    finding_status: Mapped[str] = mapped_column(String(32), nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    uncertainty: Mapped[str] = mapped_column(Text, nullable=False, default="")
    recommended_action: Mapped[str] = mapped_column(Text, nullable=False, default="")
    verification_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    warnings_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    review_status: Mapped[str] = mapped_column(String(16), nullable=False, default="open")
    review_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Structured relationship assessment behind the classification; '{}' for older findings.
    assessment_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class EvidenceSnapshot(Base):
    __tablename__ = "evidence_snapshots"
    __table_args__ = (
        CheckConstraint(f"role IN ({_sql_in(SNAPSHOT_ROLES)})", name="ck_evidence_snapshots_role"),
        Index("ix_evidence_snapshots_investigation", "investigation_id"),
        Index("ix_evidence_snapshots_entry", "entry_id"),
        Index("ix_evidence_snapshots_finding", "finding_id"),
        Index("ix_evidence_snapshots_document", "document_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    investigation_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False
    )
    entry_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("investigation_entries.id", ondelete="CASCADE"), nullable=True
    )
    finding_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("investigation_findings.id", ondelete="CASCADE"), nullable=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    evidence_label: Mapped[str] = mapped_column(String(16), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Deliberately no foreign keys below: these identify the source as it was.
    document_id: Mapped[str] = mapped_column(String(36), nullable=False)
    document_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    document_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    document_format: Mapped[str | None] = mapped_column(String(32), nullable=True)
    processing_signature: Mapped[str | None] = mapped_column(Text, nullable=True)
    chunk_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    chunk_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    block_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_start: Mapped[int | None] = mapped_column(Integer, nullable=True)
    char_end: Mapped[int | None] = mapped_column(Integer, nullable=True)
    locator_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    location_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    section_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_type: Mapped[str | None] = mapped_column(String(16), nullable=True)
    excerpt: Mapped[str] = mapped_column(Text, nullable=False)
    excerpt_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    quote: Mapped[str | None] = mapped_column(Text, nullable=True)
    quote_status: Mapped[str | None] = mapped_column(String(40), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
