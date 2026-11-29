"""Finer finding classification, qualifying evidence and a stored relationship assessment.

Revision ID: 0006_finding_classification
Revises: 0005_auth_investigations
Create Date: 2026-11-29

Additive only:

- ``investigation_findings.finding_status`` also accepts ``contractual_exception``,
  ``resolved_difference`` and ``informational``; ``severity`` also accepts ``info``.
- ``investigation_findings.assessment_json`` (default ``'{}'``) records the structured
  relationship assessment behind a classification. Existing findings keep ``'{}'``.
- ``evidence_snapshots.role`` also accepts ``qualifying``.

SQLite cannot alter a CHECK constraint, so both tables are rebuilt and every row is copied
unchanged. ``evidence_snapshots.finding_id`` cascades on delete, and dropping a parent table
with ``PRAGMA foreign_keys=ON`` deletes child rows, so snapshots are copied to a backup table
and their table dropped *before* findings are rebuilt, then restored. Row counts are compared
before the (single) migration transaction commits; any mismatch aborts and rolls back.

Downgrade maps the new values onto the nearest old ones (``inference``, ``low``,
``supporting``) and drops ``assessment_json``; that loses the finer labels by necessity.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0006_finding_classification"
down_revision: Union[str, Sequence[str], None] = "0005_auth_investigations"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

OLD_STATUSES = ("confirmed_contradiction", "potential_risk", "inference", "evidence_gap")
NEW_STATUSES = OLD_STATUSES + ("contractual_exception", "resolved_difference", "informational")
OLD_SEVERITIES = ("low", "medium", "high", "critical")
NEW_SEVERITIES = ("info",) + OLD_SEVERITIES
OLD_ROLES = ("citation", "supporting", "contradicting")
NEW_ROLES = OLD_ROLES + ("qualifying",)

FINDING_COLUMNS = (
    "id", "investigation_id", "entry_id", "title", "category", "severity", "finding_status", "explanation",
    "uncertainty", "recommended_action", "verification_passed", "warnings_json", "review_status", "review_note",
    "created_at", "updated_at",
)
SNAPSHOT_COLUMNS = (
    "id", "investigation_id", "entry_id", "finding_id", "role", "evidence_label", "position", "document_id",
    "document_filename", "document_sha256", "document_format", "processing_signature", "chunk_id", "chunk_index",
    "block_index", "char_start", "char_end", "locator_json", "location_label", "section_json", "content_type",
    "excerpt", "excerpt_sha256", "quote", "quote_status", "created_at",
)


def _in(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _timestamp(name: str) -> sa.Column:
    return sa.Column(name, sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now())


def _create_findings(name: str, statuses: Sequence[str], severities: Sequence[str], with_assessment: bool) -> None:
    columns: list[sa.Column] = [
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("investigation_id", sa.String(36), sa.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("entry_id", sa.String(36), sa.ForeignKey("investigation_entries.id", ondelete="CASCADE"), nullable=False),
        sa.Column("title", sa.String(300), nullable=False),
        sa.Column("category", sa.String(48), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("finding_status", sa.String(32), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("uncertainty", sa.Text(), nullable=False, server_default=""),
        sa.Column("recommended_action", sa.Text(), nullable=False, server_default=""),
        sa.Column("verification_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("warnings_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("review_status", sa.String(16), nullable=False, server_default="open"),
        sa.Column("review_note", sa.Text(), nullable=True),
        _timestamp("created_at"),
        _timestamp("updated_at"),
    ]
    if with_assessment:
        columns.append(sa.Column("assessment_json", sa.Text(), nullable=False, server_default="{}"))
    op.create_table(
        name,
        *columns,
        sa.CheckConstraint(f"severity IN ({_in(severities)})", name="ck_investigation_findings_severity"),
        sa.CheckConstraint(f"finding_status IN ({_in(statuses)})", name="ck_investigation_findings_status"),
        sa.CheckConstraint(
            "review_status IN ('open', 'acknowledged', 'dismissed')", name="ck_investigation_findings_review_status"
        ),
    )


def _create_snapshots(roles: Sequence[str]) -> None:
    op.create_table(
        "evidence_snapshots",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("investigation_id", sa.String(36), sa.ForeignKey("investigations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("entry_id", sa.String(36), sa.ForeignKey("investigation_entries.id", ondelete="CASCADE"), nullable=True),
        sa.Column("finding_id", sa.String(36), sa.ForeignKey("investigation_findings.id", ondelete="CASCADE"), nullable=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("evidence_label", sa.String(16), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("document_id", sa.String(36), nullable=False),
        sa.Column("document_filename", sa.String(255), nullable=False),
        sa.Column("document_sha256", sa.String(64), nullable=False),
        sa.Column("document_format", sa.String(32), nullable=True),
        sa.Column("processing_signature", sa.Text(), nullable=True),
        sa.Column("chunk_id", sa.String(36), nullable=True),
        sa.Column("chunk_index", sa.Integer(), nullable=True),
        sa.Column("block_index", sa.Integer(), nullable=True),
        sa.Column("char_start", sa.Integer(), nullable=True),
        sa.Column("char_end", sa.Integer(), nullable=True),
        sa.Column("locator_json", sa.Text(), nullable=True),
        sa.Column("location_label", sa.String(255), nullable=True),
        sa.Column("section_json", sa.Text(), nullable=True),
        sa.Column("content_type", sa.String(16), nullable=True),
        sa.Column("excerpt", sa.Text(), nullable=False),
        sa.Column("excerpt_sha256", sa.String(64), nullable=False),
        sa.Column("quote", sa.Text(), nullable=True),
        sa.Column("quote_status", sa.String(40), nullable=True),
        _timestamp("created_at"),
        sa.CheckConstraint(f"role IN ({_in(roles)})", name="ck_evidence_snapshots_role"),
    )
    op.create_index("ix_evidence_snapshots_investigation", "evidence_snapshots", ["investigation_id"])
    op.create_index("ix_evidence_snapshots_entry", "evidence_snapshots", ["entry_id"])
    op.create_index("ix_evidence_snapshots_finding", "evidence_snapshots", ["finding_id"])
    op.create_index("ix_evidence_snapshots_document", "evidence_snapshots", ["document_id"])


def _count(bind: sa.engine.Connection, table: str) -> int:
    return int(bind.execute(sa.text(f"SELECT COUNT(*) FROM {table}")).scalar_one())


def _rebuild(
    *,
    statuses: Sequence[str],
    severities: Sequence[str],
    roles: Sequence[str],
    with_assessment: bool,
    status_sql: str,
    severity_sql: str,
    role_sql: str,
) -> None:
    bind = op.get_bind()
    findings_before = _count(bind, "investigation_findings")
    snapshots_before = _count(bind, "evidence_snapshots")

    op.execute("DROP TABLE IF EXISTS _ed_snapshot_backup")
    op.execute("CREATE TABLE _ed_snapshot_backup AS SELECT * FROM evidence_snapshots")
    op.drop_table("evidence_snapshots")

    op.execute("DROP TABLE IF EXISTS _ed_findings_new")
    _create_findings("_ed_findings_new", statuses, severities, with_assessment)
    plain = [c for c in FINDING_COLUMNS if c not in ("severity", "finding_status")]
    op.execute(
        f"INSERT INTO _ed_findings_new ({', '.join(plain)}, severity, finding_status) "
        f"SELECT {', '.join(plain)}, {severity_sql}, {status_sql} FROM investigation_findings"
    )
    op.drop_table("investigation_findings")
    op.execute("ALTER TABLE _ed_findings_new RENAME TO investigation_findings")
    op.create_index("ix_investigation_findings_investigation", "investigation_findings", ["investigation_id"])

    _create_snapshots(roles)
    plain_snap = [c for c in SNAPSHOT_COLUMNS if c != "role"]
    op.execute(
        f"INSERT INTO evidence_snapshots ({', '.join(plain_snap)}, role) "
        f"SELECT {', '.join(plain_snap)}, {role_sql} FROM _ed_snapshot_backup"
    )
    op.execute("DROP TABLE _ed_snapshot_backup")

    findings_after = _count(bind, "investigation_findings")
    snapshots_after = _count(bind, "evidence_snapshots")
    if (findings_after, snapshots_after) != (findings_before, snapshots_before):
        raise RuntimeError(
            "Row counts changed while rebuilding investigation tables "
            f"(findings {findings_before}->{findings_after}, snapshots {snapshots_before}->{snapshots_after}); "
            "the migration was rolled back."
        )


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "assessment_json" in {c["name"] for c in inspector.get_columns("investigation_findings")}:
        return
    _rebuild(
        statuses=NEW_STATUSES,
        severities=NEW_SEVERITIES,
        roles=NEW_ROLES,
        with_assessment=True,
        status_sql="finding_status",
        severity_sql="severity",
        role_sql="role",
    )


def downgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "assessment_json" not in {c["name"] for c in inspector.get_columns("investigation_findings")}:
        return
    _rebuild(
        statuses=OLD_STATUSES,
        severities=OLD_SEVERITIES,
        roles=OLD_ROLES,
        with_assessment=False,
        status_sql=f"CASE WHEN finding_status IN ({_in(OLD_STATUSES)}) THEN finding_status ELSE 'inference' END",
        severity_sql="CASE WHEN severity = 'info' THEN 'low' ELSE severity END",
        role_sql="CASE WHEN role = 'qualifying' THEN 'supporting' ELSE role END",
    )
