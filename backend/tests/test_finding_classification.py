"""Finding classification controls and the 0006 migration.

Model output here is hand-written test data (no provider is called). Each control states the
classification a careful reviewer would expect; the deterministic rules must reach it from the
relationship assessment, without trusting the model's proposed status.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError
from starlette.testclient import TestClient

from app.db.init_db import DatabaseSchemaError, verify_database_schema
from app.main import app
from app.services import investigation_analysis
from app.services.extraction import BlockContentType, PdfPageLocator
from app.services.investigation_analysis import (
    RELATIONSHIP_FIELDS,
    calibrate_severity,
    classify_contradiction,
    verify_findings,
)
from app.services.retrieval import RetrievedEvidence
from tests.sprint2_support import BACKEND_ROOT, ApiEnv, build_api_env
from tests.test_investigations import StubProvider, _upload_and_process

POLICY = (
    "Section 4. Payment is due within 30 days of invoice for all suppliers. "
    "Section 9. Notwithstanding Section 4, Supplier Kestrel Ltd is paid within 45 days under its master agreement."
)
MINUTES = (
    "Finance proposed raising the Tier 1 hotel limit from INR 6,500 to INR 7,200. "
    "The proposal was deferred. No policy change was approved."
)
SCHEDULE = "Phase 2 target completion date: 30 June 2026. Phase 2 was completed on 12 May 2026."
AMENDMENT = "Policy version 4.0 supersedes version 3.0 in full. The claim window is 30 days (previously 15 days)."
SCOPES = "Employees in India claim within 15 days. Employees posted to the Singapore office claim within 30 days."


def _ev(text: str, eid: str) -> RetrievedEvidence:
    return RetrievedEvidence(
        chunk_id=f"chunk-{eid}", document_id=f"doc-{eid}", filename=f"{eid}.pdf", chunk_index=0, block_index=0,
        char_start=0, char_end=len(text), text=text, token_count=10, locator=PdfPageLocator(1), section=None,
        content_type=BlockContentType.TEXT, retrieval_channels=("lexical",), lexical_rank=1, lexical_score=1.0,
        semantic_rank=None, semantic_score=None, rrf_score=0.5,
    )


def _relationship(**overrides: str) -> dict[str, str]:
    values = {name: "yes" for name in RELATIONSHIP_FIELDS}
    values.update(specific_exception_applies="no", superseded_or_amended="no", resolved_by_documents="no")
    values.update(overrides)
    return {**values, "rationale": "test"}


def _finding(supporting: list, contradicting: list, relationship: dict | None, **extra) -> dict:  # noqa: ANN003
    return {
        "title": extra.pop("title", "Apparent conflict"),
        "category": extra.pop("category", "conflicting_statements"),
        "severity": extra.pop("severity", "high"),
        "finding_status": extra.pop("finding_status", "confirmed_contradiction"),
        "explanation": extra.pop("explanation", "Two passages appear to differ."),
        "supporting_evidence": [{"evidence_id": e, "quote": q} for e, q in supporting],
        "contradicting_evidence": [{"evidence_id": e, "quote": q} for e, q in contradicting],
        "qualifying_evidence": [{"evidence_id": e, "quote": q} for e, q in extra.pop("qualifying", [])],
        "relationship": relationship,
        "uncertainty": "",
        "recommended_action": "Review.",
    }


def _run(raw: list[dict], evidence: dict[str, RetrievedEvidence]):  # noqa: ANN202
    return verify_findings(raw, evidence, max_findings=10)


# ---------------------------------------------------------------- positive and negative controls


def test_confirmed_contradiction_stands_only_with_a_complete_assessment() -> None:
    evidence = {"E1": _ev("CA-7 was approved by the board on 2024-03-01.", "E1"),
                "E2": _ev("On 2024-03-01 the board deferred CA-7; it was not approved.", "E2")}
    (kept,), _ = _run([_finding([("E1", "approved by the board")], [("E2", "it was not approved")], _relationship())],
                      evidence)
    assert kept.finding_status == "confirmed_contradiction" and kept.severity == "high"
    assert kept.assessment["classification_notes"] == []

    (missing,), _ = _run([_finding([("E1", "approved by the board")], [("E2", "it was not approved")], None)], evidence)
    assert missing.finding_status == "potential_risk"
    assert "no relationship assessment" in missing.assessment["classification_notes"][0]


def test_deliberate_contractual_exception_is_not_a_conflict() -> None:
    evidence = {"E1": _ev(POLICY, "E1")}
    (kept,), _ = _run(
        [_finding([("E1", "Payment is due within 30 days")], [("E1", "Kestrel Ltd is paid within 45 days")],
                  _relationship(specific_exception_applies="yes"), qualifying=[("E1", "Notwithstanding Section 4")])],
        evidence,
    )
    # Same passage on both sides: a contradiction needs a separate passage, so it is a potential risk at most.
    assert kept.finding_status == "potential_risk"

    split = {"E1": _ev(POLICY.split(" Section 9.")[0], "E1"), "E2": _ev("Section 9." + POLICY.split(" Section 9.")[1], "E2")}
    (exception,), _ = _run(
        [_finding([("E1", "Payment is due within 30 days")], [("E2", "Kestrel Ltd is paid within 45 days")],
                  _relationship(specific_exception_applies="yes"), qualifying=[("E2", "Notwithstanding Section 4")])],
        split,
    )
    assert exception.finding_status == "contractual_exception"
    assert exception.severity == "info"  # never styled or counted as a risk
    assert [q.quote for q in exception.qualifying] == ["Notwithstanding Section 4"]


def test_proposal_next_to_the_approved_rule_is_informational() -> None:
    evidence = {"E1": _ev("Tier 1 hotel limit: INR 6,500 per night.", "E1"), "E2": _ev(MINUTES, "E2")}
    (kept,), _ = _run(
        [_finding([("E1", "INR 6,500")], [("E2", "INR 7,200")], _relationship(both_operative="no"),
                  explanation="Policy says INR 6,500; minutes mention INR 7,200.")],
        evidence,
    )
    assert kept.finding_status == "informational" and kept.severity == "info"


def test_an_exception_claimed_without_a_quoted_qualifying_clause_stays_a_risk() -> None:
    """Document text can steer the model's relationship assessment ("an exception applies").

    Lifting a risk therefore needs the clause itself, quoted and verified; a bare assessment, or a
    direct exception/resolved status, is not enough.
    """
    split = {"E1": _ev(POLICY.split(" Section 9.")[0], "E1"), "E2": _ev("Section 9." + POLICY.split(" Section 9.")[1], "E2")}
    claimed = _finding([("E1", "Payment is due within 30 days")], [("E2", "Kestrel Ltd is paid within 45 days")],
                       _relationship(specific_exception_applies="yes"))
    (kept,), _ = _run([claimed], split)
    assert kept.finding_status == "potential_risk" and kept.severity != "info"
    assert "no verified qualifying quote" in kept.assessment["classification_notes"][-1]

    direct = _finding([("E1", "Payment is due within 30 days")], [], None, finding_status="resolved_difference",
                      severity="info", qualifying=[("E2", "invented amendment text")])
    (kept_direct,), _ = _run([direct], split)
    assert kept_direct.finding_status == "potential_risk" and kept_direct.severity == "low"
    assert kept_direct.qualifying == []  # the unverifiable qualifier was dropped, not trusted


def test_a_proposed_potential_risk_is_lifted_only_by_a_definite_assessment() -> None:
    evidence = {"E1": _ev("Tier 1 hotel limit: INR 6,500 per night.", "E1"), "E2": _ev(MINUTES, "E2")}

    def run(relationship: dict | None):  # noqa: ANN202
        (kept,), _ = _run(
            [_finding([("E1", "INR 6,500")], [("E2", "INR 7,200")], relationship, finding_status="potential_risk",
                      severity="medium", explanation="Policy says INR 6,500; minutes mention INR 7,200.")],
            evidence,
        )
        return kept

    lifted = run(_relationship(both_operative="no"))
    assert lifted.finding_status == "informational" and lifted.severity == "info"
    assert "Reclassified from potential risk" in lifted.assessment["classification_notes"][0]
    assert run(_relationship(both_operative="unclear")).finding_status == "potential_risk"
    assert run(None).finding_status == "potential_risk"
    # A complete "this is a real conflict" assessment never escalates a proposed potential risk.
    assert run(_relationship()).finding_status == "potential_risk"


def test_explicit_supersession_is_a_resolved_difference() -> None:
    evidence = {"E1": _ev("Policy version 3.0: claims within 15 days.", "E1"), "E2": _ev(AMENDMENT, "E2")}
    (kept,), _ = _run(
        [_finding([("E1", "claims within 15 days")], [("E2", "The claim window is 30 days")],
                  _relationship(superseded_or_amended="yes"), qualifying=[("E2", "supersedes version 3.0 in full")])],
        evidence,
    )
    assert kept.finding_status == "resolved_difference" and kept.severity == "info"


def test_different_scopes_and_early_completion_are_not_conflicts() -> None:
    scopes = {"E1": _ev(SCOPES.split(". ")[0] + ".", "E1"), "E2": _ev(SCOPES.split(". ")[1], "E2")}
    (scope,), _ = _run(
        [_finding([("E1", "claim within 15 days")], [("E2", "claim within 30 days")], _relationship(same_scope="no"))],
        scopes,
    )
    assert scope.finding_status == "informational"

    schedule = {"E1": _ev(SCHEDULE.split(". ")[0] + ".", "E1"), "E2": _ev(SCHEDULE.split(". ")[1], "E2")}
    (early,), _ = _run(
        [_finding([("E1", "30 June 2026")], [("E2", "completed on 12 May 2026")],
                  _relationship(statements_incompatible="no"), category="date_conflict")],
        schedule,
    )
    assert early.finding_status == "informational"
    assert "completion before a target date" in early.assessment["classification_notes"][0]


def test_unclear_assessment_cannot_confirm_a_contradiction() -> None:
    for field_name in RELATIONSHIP_FIELDS:
        status, reason = classify_contradiction(_relationship(**{field_name: "unclear"}))
        assert status == "potential_risk", field_name
        assert reason


def test_missing_approval_stays_an_evidence_gap_with_calibrated_severity() -> None:
    evidence = {"E1": _ev("Payment of USD 40,000 was released subject to CFO approval.", "E1")}
    (gap,), _ = _run(
        [_finding([("E1", "subject to CFO approval")], [], None, finding_status="evidence_gap",
                  category="missing_evidence", severity="critical", explanation="No CFO approval record is present.")],
        evidence,
    )
    assert gap.finding_status == "evidence_gap"
    assert gap.severity == "medium"  # absence of a record is not proof; capped
    assert "Absence of a record" in gap.uncertainty


def test_severity_ceilings() -> None:
    assert calibrate_severity("potential_risk", "critical") == "high"
    assert calibrate_severity("inference", "high") == "medium"
    assert calibrate_severity("informational", "high") == "info"
    assert calibrate_severity("confirmed_contradiction", "info") == "low"
    assert calibrate_severity("confirmed_contradiction", "critical") == "critical"


def test_duplicates_are_merged_and_fabricated_qualifiers_are_dropped() -> None:
    evidence = {"E1": _ev("CA-7 was approved by the board.", "E1"), "E2": _ev("CA-7 was not approved.", "E2")}
    first = _finding([("E1", "approved by the board")], [("E2", "CA-7 was not approved")], _relationship(),
                     qualifying=[("E2", "a waiver was granted")])
    duplicate = dict(first, title="Same issue, new title")
    kept, rejected = _run([first, duplicate], evidence)
    assert len(kept) == 1
    assert any("duplicate" in r for r in rejected)
    assert kept[0].qualifying == []
    assert any("not found verbatim" in w for w in kept[0].warnings)


# ---------------------------------------------------------------- persistence through the API


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def test_qualifying_evidence_and_assessment_are_persisted_and_reported(
    env: ApiEnv, monkeypatch: pytest.MonkeyPatch
) -> None:
    def script(evidence):  # noqa: ANN001, ANN202
        rule_id, _ = evidence["rule.txt"]
        exc_id, _ = evidence["kestrel.txt"]
        return {
            "findings": [
                _finding([(rule_id, "Payment is due within 30 days")], [(exc_id, "Kestrel Ltd is paid within 45 days")],
                         _relationship(specific_exception_applies="yes"), qualifying=[(exc_id, "Notwithstanding Section 4")],
                         title="Kestrel payment term differs from the general rule", category="contractual_discrepancy")
            ],
            "coverage_notes": "",
        }

    monkeypatch.setattr(investigation_analysis, "build_llm_provider", lambda _s: StubProvider(script))
    with TestClient(app) as client:
        ids = [
            _upload_and_process(client, "rule.txt", POLICY.split(" Section 9.")[0]),
            _upload_and_process(client, "kestrel.txt", "Section 9." + POLICY.split(" Section 9.")[1]),
        ]
        inv = client.post("/investigations", json={"title": "Terms", "document_ids": ids}).json()
        detail = client.post(f"/investigations/{inv['id']}/analyze", json={}).json()
        (finding,) = detail["findings"]
        assert (finding["finding_status"], finding["severity"]) == ("contractual_exception", "info")
        assert [q["quote"] for q in finding["qualifying_evidence"]] == ["Notwithstanding Section 4"]
        assert finding["assessment"]["proposed_status"] == "confirmed_contradiction"

        filtered = client.get("/findings", params={"finding_status": "contractual_exception"}).json()
        assert filtered["total"] == 1
        assert client.get("/findings", params={"finding_status": "confirmed_contradiction"}).json()["total"] == 0

        report = client.get(f"/investigations/{inv['id']}/report.md").text
        assert "contractual exception (not a conflict)" in report
        assert "Qualifying evidence:" in report and "Notwithstanding Section 4" in report


# ---------------------------------------------------------------- migration 0006


def _config(db_path: Path) -> Config:
    config = Config(str(BACKEND_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    config.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    return config


def _seed_0005(db_path: Path, *, bogus_severity: bool = False) -> None:
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO investigations (id, title) VALUES ('inv', 'Legacy')"))
            conn.execute(text(
                "INSERT INTO investigation_entries (id, investigation_id, kind, question) VALUES ('ent', 'inv', 'analysis', 'q')"
            ))
            for index, (status, severity) in enumerate(
                [("confirmed_contradiction", "high"), ("evidence_gap", "medium"), ("inference", "low")]
            ):
                conn.execute(text(
                    "INSERT INTO investigation_findings (id, investigation_id, entry_id, title, category, severity, "
                    "finding_status, explanation, review_status, review_note) VALUES "
                    f"('f{index}', 'inv', 'ent', 'Legacy {index}', 'conflicting_statements', '{severity}', '{status}', "
                    "'explained', 'acknowledged', 'kept by reviewer')"
                ))
                for role in ("supporting", "contradicting"):
                    conn.execute(text(
                        "INSERT INTO evidence_snapshots (id, investigation_id, entry_id, finding_id, role, evidence_label, "
                        "document_id, document_filename, document_sha256, excerpt, excerpt_sha256, quote, quote_status) "
                        f"VALUES ('{uuid.uuid4()}', 'inv', 'ent', 'f{index}', '{role}', 'E{index}', 'doc', 'a.pdf', "
                        f"'{'a' * 64}', 'historical excerpt', '{'b' * 64}', 'quote', 'exact_match')"
                    ))
            if bogus_severity:
                conn.execute(text("PRAGMA ignore_check_constraints = ON"))
                conn.execute(text(
                    "INSERT INTO investigation_findings (id, investigation_id, entry_id, title, category, severity, "
                    "finding_status, explanation) VALUES ('bad', 'inv', 'ent', 'Corrupt', 'conflicting_statements', "
                    "'extreme', 'inference', 'x')"
                ))
    finally:
        engine.dispose()


def _dump(db_path: Path) -> tuple[list, list, str]:
    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.connect() as conn:
            findings = conn.execute(text(
                "SELECT id, title, severity, finding_status, review_status, review_note, created_at FROM investigation_findings ORDER BY id"
            )).all()
            snapshots = conn.execute(text(
                "SELECT id, finding_id, role, excerpt, quote, created_at FROM evidence_snapshots ORDER BY id"
            )).all()
            version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        return [tuple(r) for r in findings], [tuple(r) for r in snapshots], version
    finally:
        engine.dispose()


def test_0006_upgrade_preserves_every_finding_and_snapshot(env: ApiEnv) -> None:
    env.engine.dispose()
    config = _config(env.db_path)
    command.downgrade(config, "0005_auth_investigations")
    engine = create_engine(f"sqlite:///{env.db_path}")
    try:
        with pytest.raises(DatabaseSchemaError, match="assessment_json"):
            verify_database_schema(engine)  # the app refuses to start on a 0005 database
    finally:
        engine.dispose()
    _seed_0005(env.db_path)
    findings, snapshots, version = _dump(env.db_path)
    assert version == "0005_auth_investigations" and len(findings) == 3 and len(snapshots) == 6

    command.upgrade(config, "head")
    up_findings, up_snapshots, up_version = _dump(env.db_path)
    assert up_version == "0006_finding_classification"
    assert (up_findings, up_snapshots) == (findings, snapshots)

    engine = create_engine(f"sqlite:///{env.db_path}")
    try:
        verify_database_schema(engine)
        inspector = inspect(engine)
        assert {"ix_evidence_snapshots_finding", "ix_evidence_snapshots_document"} <= {
            i["name"] for i in inspector.get_indexes("evidence_snapshots")
        }
        assert not [t for t in inspector.get_table_names() if t.startswith("_ed_")]
        with engine.begin() as conn:
            conn.execute(text("PRAGMA foreign_keys = ON"))
            assert conn.execute(text("SELECT DISTINCT assessment_json FROM investigation_findings")).scalars().all() == ["{}"]
            conn.execute(text("UPDATE investigation_findings SET finding_status='contractual_exception', severity='info' WHERE id='f0'"))
            conn.execute(text("UPDATE evidence_snapshots SET role='qualifying' WHERE finding_id='f1' AND role='contradicting'"))
            with pytest.raises(IntegrityError):
                conn.execute(text("UPDATE investigation_findings SET finding_status='fraud' WHERE id='f2'"))
        with engine.begin() as conn:
            conn.execute(text("PRAGMA foreign_keys = ON"))
            conn.execute(text("DELETE FROM investigation_findings WHERE id='f2'"))  # cascade still wired
            assert conn.execute(text("SELECT COUNT(*) FROM evidence_snapshots WHERE finding_id='f2'")).scalar_one() == 0
    finally:
        engine.dispose()

    command.downgrade(config, "0005_auth_investigations")
    down_findings, down_snapshots, _ = _dump(env.db_path)
    by_id = {row[0]: row for row in down_findings}
    assert (by_id["f0"][2], by_id["f0"][3]) == ("low", "inference")  # nearest old values
    assert {row[2] for row in down_snapshots} <= {"supporting", "contradicting", "citation"}
    assert len(down_snapshots) == 4


def test_0006_failure_midway_rolls_back_completely(env: ApiEnv) -> None:
    env.engine.dispose()
    config = _config(env.db_path)
    command.downgrade(config, "0005_auth_investigations")
    _seed_0005(env.db_path, bogus_severity=True)
    before = _dump(env.db_path)

    # The corrupt row violates the rebuilt table's CHECK only after snapshots were moved aside.
    with pytest.raises(IntegrityError):
        command.upgrade(config, "head")

    assert _dump(env.db_path) == before
    engine = create_engine(f"sqlite:///{env.db_path}")
    try:
        inspector = inspect(engine)
        assert not [t for t in inspector.get_table_names() if t.startswith("_ed_")]
        assert "assessment_json" not in {c["name"] for c in inspector.get_columns("investigation_findings")}
    finally:
        engine.dispose()


def test_assessment_payload_is_json_serializable() -> None:
    evidence = {"E1": _ev("A was approved.", "E1"), "E2": _ev("A was not approved.", "E2")}
    (kept,), _ = _run([_finding([("E1", "A was approved.")], [("E2", "A was not approved.")], _relationship())], evidence)
    assert json.loads(json.dumps(kept.assessment))["relationship"]["rationale"] == "test"
