"""Add users, bearer sessions, document access control and investigations.

Revision ID: 0005_auth_investigations
Revises: 0004_universal_provenance
Create Date: 2026-11-26

Documents gain ``owner_user_id``, ``department`` and ``access_level``. Existing
rows receive ``access_level='restricted'`` and no owner, so they are visible to
administrators only until reclassified (deny by default).

The documents table is altered strictly in place (ALTER TABLE ADD/DROP COLUMN)
and never recreated: on SQLite a batch recreate would DROP the table under
``PRAGMA foreign_keys=ON`` and cascade-delete its blocks, chunks and embeddings.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005_auth_investigations"
down_revision: Union[str, Sequence[str], None] = "0004_universal_provenance"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _timestamp(name: str, *, nullable: bool = False, default: bool = True) -> sa.Column:
    return sa.Column(
        name,
        sa.DateTime(timezone=True),
        nullable=nullable,
        server_default=sa.func.now() if default else None,
    )


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())

    if "users" not in tables:
        op.create_table(
            "users",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("username", sa.String(64), nullable=False, unique=True),
            sa.Column("display_name", sa.String(128), nullable=True),
            sa.Column("password_hash", sa.Text(), nullable=False),
            sa.Column("role", sa.String(16), nullable=False),
            sa.Column("department", sa.String(128), nullable=True),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
            sa.Column("failed_login_count", sa.Integer(), nullable=False, server_default="0"),
            _timestamp("locked_until", nullable=True, default=False),
            _timestamp("last_login_at", nullable=True, default=False),
            _timestamp("created_at"),
            sa.CheckConstraint("role IN ('admin', 'analyst')", name="ck_users_role"),
        )

    if "auth_sessions" not in tables:
        op.create_table(
            "auth_sessions",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "user_id",
                sa.String(36),
                sa.ForeignKey("users.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("token_sha256", sa.String(64), nullable=False, unique=True),
            _timestamp("created_at"),
            _timestamp("expires_at", default=False),
            _timestamp("revoked_at", nullable=True, default=False),
        )
        op.create_index("ix_auth_sessions_user_id", "auth_sessions", ["user_id"])

    document_columns = {column["name"] for column in inspector.get_columns("documents")}
    with op.batch_alter_table("documents", recreate="never") as batch_op:
        if "owner_user_id" not in document_columns:
            batch_op.add_column(sa.Column("owner_user_id", sa.String(36), nullable=True))
        if "department" not in document_columns:
            batch_op.add_column(sa.Column("department", sa.String(128), nullable=True))
        if "access_level" not in document_columns:
            batch_op.add_column(
                sa.Column(
                    "access_level",
                    sa.String(16),
                    nullable=False,
                    server_default="restricted",
                )
            )
    document_indexes = {index["name"] for index in inspector.get_indexes("documents")}
    if "ix_documents_owner_user_id" not in document_indexes:
        op.create_index("ix_documents_owner_user_id", "documents", ["owner_user_id"])

    if "investigations" not in tables:
        op.create_table(
            "investigations",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column("title", sa.String(200), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column(
                "created_by_user_id",
                sa.String(36),
                sa.ForeignKey("users.id", ondelete="SET NULL"),
                nullable=True,
            ),
            sa.Column("scope_document_ids_json", sa.Text(), nullable=False, server_default="[]"),
            _timestamp("created_at"),
            _timestamp("updated_at"),
        )
        op.create_index(
            "ix_investigations_created_by_user_id", "investigations", ["created_by_user_id"]
        )

    if "investigation_entries" not in tables:
        op.create_table(
            "investigation_entries",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "investigation_id",
                sa.String(36),
                sa.ForeignKey("investigations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column("kind", sa.String(16), nullable=False),
            sa.Column("question", sa.Text(), nullable=False),
            sa.Column("answer", sa.Text(), nullable=True),
            sa.Column("answer_status", sa.String(32), nullable=True),
            sa.Column("uncertainty_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("warnings_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column("verification_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("coverage_json", sa.Text(), nullable=False, server_default="{}"),
            sa.Column("verification_passed", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("retrieval_mode", sa.String(32), nullable=True),
            sa.Column("llm_provider", sa.String(64), nullable=True),
            sa.Column("llm_model", sa.String(255), nullable=True),
            sa.Column("scope_document_ids_json", sa.Text(), nullable=False, server_default="[]"),
            sa.Column(
                "created_by_user_id",
                sa.String(36),
                sa.ForeignKey("users.id", ondelete="SET NULL"),
                nullable=True,
            ),
            _timestamp("created_at"),
            sa.CheckConstraint("kind IN ('question', 'analysis')", name="ck_investigation_entries_kind"),
        )
        op.create_index(
            "ix_investigation_entries_investigation",
            "investigation_entries",
            ["investigation_id", "created_at"],
        )

    if "investigation_findings" not in tables:
        op.create_table(
            "investigation_findings",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "investigation_id",
                sa.String(36),
                sa.ForeignKey("investigations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "entry_id",
                sa.String(36),
                sa.ForeignKey("investigation_entries.id", ondelete="CASCADE"),
                nullable=False,
            ),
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
            sa.CheckConstraint(
                "severity IN ('low', 'medium', 'high', 'critical')",
                name="ck_investigation_findings_severity",
            ),
            sa.CheckConstraint(
                "finding_status IN ('confirmed_contradiction', 'potential_risk', 'inference', 'evidence_gap')",
                name="ck_investigation_findings_status",
            ),
            sa.CheckConstraint(
                "review_status IN ('open', 'acknowledged', 'dismissed')",
                name="ck_investigation_findings_review_status",
            ),
        )
        op.create_index(
            "ix_investigation_findings_investigation", "investigation_findings", ["investigation_id"]
        )

    if "evidence_snapshots" not in tables:
        op.create_table(
            "evidence_snapshots",
            sa.Column("id", sa.String(36), primary_key=True),
            sa.Column(
                "investigation_id",
                sa.String(36),
                sa.ForeignKey("investigations.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "entry_id",
                sa.String(36),
                sa.ForeignKey("investigation_entries.id", ondelete="CASCADE"),
                nullable=True,
            ),
            sa.Column(
                "finding_id",
                sa.String(36),
                sa.ForeignKey("investigation_findings.id", ondelete="CASCADE"),
                nullable=True,
            ),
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
            sa.CheckConstraint(
                "role IN ('citation', 'supporting', 'contradicting')",
                name="ck_evidence_snapshots_role",
            ),
        )
        op.create_index("ix_evidence_snapshots_investigation", "evidence_snapshots", ["investigation_id"])
        op.create_index("ix_evidence_snapshots_entry", "evidence_snapshots", ["entry_id"])
        op.create_index("ix_evidence_snapshots_finding", "evidence_snapshots", ["finding_id"])
        op.create_index("ix_evidence_snapshots_document", "evidence_snapshots", ["document_id"])


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())

    for table in (
        "evidence_snapshots",
        "investigation_findings",
        "investigation_entries",
        "investigations",
    ):
        if table in tables:
            op.drop_table(table)

    document_indexes = {index["name"] for index in inspector.get_indexes("documents")}
    if "ix_documents_owner_user_id" in document_indexes:
        op.drop_index("ix_documents_owner_user_id", table_name="documents")
    document_columns = {column["name"] for column in inspector.get_columns("documents")}
    for column in ("access_level", "department", "owner_user_id"):
        if column in document_columns:
            # In-place DROP COLUMN (SQLite >= 3.35); never a table recreate.
            op.execute(sa.text(f"ALTER TABLE documents DROP COLUMN {column}"))

    if "auth_sessions" in tables:
        op.drop_table("auth_sessions")
    if "users" in tables:
        op.drop_table("users")
