"""Real bearer-session authentication and server-side document authorization."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from starlette.testclient import TestClient

from app.core.config import settings
from app.db.models.document import Document
from app.db.models.user import AuthSession
from app.main import app
from app.services import auth as auth_service
from app.services import qa as qa_service
from app.services.access import Principal
from app.services.retrieval import DocumentScopeError, retrieve_evidence
from tests.sprint2_support import ApiEnv, build_api_env, make_pdf

pytestmark = pytest.mark.real_auth

PASSWORD = "correct-horse-battery"


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def _users(env: ApiEnv) -> None:
    with env.session_factory() as session:
        auth_service.create_user(session, username="admin", password=PASSWORD, role="admin")
        auth_service.create_user(
            session, username="fin1", password=PASSWORD, role="analyst", department="Finance"
        )
        auth_service.create_user(
            session, username="fin2", password=PASSWORD, role="analyst", department="finance"
        )
        auth_service.create_user(
            session, username="ops1", password=PASSWORD, role="analyst", department="Operations"
        )


def _login(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/auth/login", json={"username": username, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def _upload(client: TestClient, headers: dict[str, str], name: str, text: str, **form: str) -> str:
    response = client.post(
        "/documents",
        headers=headers,
        files={"file": (name, make_pdf([text]), "application/pdf")},
        data=form,
    )
    assert response.status_code == 201, response.text
    doc_id = response.json()["id"]
    assert client.post(f"/documents/{doc_id}/process", headers=headers).status_code == 200
    return doc_id


def test_unauthenticated_requests_are_rejected_and_health_is_public(env: ApiEnv) -> None:
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        for method, path in [
            ("get", "/documents"),
            ("get", "/investigations"),
            ("get", "/findings"),
            ("get", "/system/status"),
            ("post", "/qa"),
        ]:
            response = getattr(client, method)(path) if method == "get" else client.post(path, json={"question": "x"})
            assert response.status_code == 401, path
            assert response.headers.get("www-authenticate") == "Bearer"
        bad = client.get("/documents", headers={"Authorization": "Bearer not-a-token"})
        assert bad.status_code == 401


def test_login_logout_tokens_are_hashed_and_lockout_applies(env: ApiEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    _users(env)
    monkeypatch.setattr(settings, "auth_max_failed_logins", 3)
    with TestClient(app) as client:
        headers = _login(client, "fin1")
        token = headers["Authorization"].split()[1]
        me = client.get("/auth/me", headers=headers).json()
        assert me["username"] == "fin1" and me["role"] == "analyst" and me["department"] == "Finance"

        with env.session_factory() as session:
            stored = session.scalars(select(AuthSession.token_sha256)).all()
            assert token not in stored and len(stored) == 1

        assert client.post("/auth/logout", headers=headers).status_code == 204
        assert client.get("/auth/me", headers=headers).status_code == 401

        for _ in range(3):
            wrong = client.post("/auth/login", json={"username": "ops1", "password": "wrong-password!"})
            assert wrong.status_code == 401
        locked = client.post("/auth/login", json={"username": "ops1", "password": PASSWORD})
        assert locked.status_code == 429
        unknown = client.post("/auth/login", json={"username": "nobody", "password": PASSWORD})
        assert unknown.status_code == 401
        assert unknown.json()["detail"] == wrong.json()["detail"]


def test_user_administration_is_admin_only(env: ApiEnv) -> None:
    _users(env)
    with TestClient(app) as client:
        analyst = _login(client, "fin1")
        admin = _login(client, "admin")
        assert client.get("/users", headers=analyst).status_code == 403
        created = client.post(
            "/users",
            headers=admin,
            json={"username": "new.analyst", "password": PASSWORD, "role": "analyst", "department": "Legal"},
        )
        assert created.status_code == 201
        assert "password" not in created.text.lower()
        short = client.post(
            "/users", headers=admin, json={"username": "x2", "password": "short", "role": "analyst"}
        )
        assert short.status_code == 422
        deactivated = client.patch(
            f"/users/{created.json()['id']}", headers=admin, json={"is_active": False}
        )
        assert deactivated.json()["is_active"] is False
        assert client.post(
            "/auth/login", json={"username": "new.analyst", "password": PASSWORD}
        ).status_code == 401


def test_document_visibility_follows_access_levels_and_hides_existence(env: ApiEnv) -> None:
    _users(env)
    with TestClient(app) as client:
        fin1, fin2, ops1, admin = (_login(client, u) for u in ("fin1", "fin2", "ops1", "admin"))
        dept_doc = _upload(client, fin1, "dept.pdf", "Finance department ledger variance 4500.")
        restricted = _upload(
            client, fin1, "private.pdf", "Restricted personnel note 9911.", access_level="restricted"
        )
        org_doc = _upload(
            client, ops1, "policy.pdf", "Organization-wide travel policy 6500.", access_level="organization"
        )

        def visible(headers: dict[str, str]) -> set[str]:
            return {d["id"] for d in client.get("/documents", headers=headers).json()["documents"]}

        assert visible(fin1) == {dept_doc, restricted, org_doc}
        assert visible(fin2) == {dept_doc, org_doc}  # same department, case-insensitive
        assert visible(ops1) == {org_doc}
        assert visible(admin) == {dept_doc, restricted, org_doc}

        for path in ("", "/status", "/evidence"):
            response = client.get(f"/documents/{restricted}{path}", headers=fin2)
            assert response.status_code == 404
            assert response.json()["detail"] == f"Document '{restricted}' was not found."
        assert client.post(f"/documents/{restricted}/process", headers=ops1).status_code == 404
        assert client.delete(f"/documents/{dept_doc}", headers=ops1).status_code == 404
        # Visible but not owned: cannot delete or reclassify.
        assert client.delete(f"/documents/{dept_doc}", headers=fin2).status_code == 403
        assert client.patch(
            f"/documents/{dept_doc}/access", headers=fin2, json={"access_level": "organization"}
        ).status_code == 403
        # Analysts cannot push a document into another department.
        assert client.patch(
            f"/documents/{dept_doc}/access",
            headers=fin1,
            json={"access_level": "department", "department": "Operations"},
        ).status_code == 403
        assert client.patch(
            f"/documents/{dept_doc}/access", headers=fin1, json={"access_level": "organization"}
        ).status_code == 200
        assert dept_doc in visible(ops1)


def test_retrieval_and_qa_never_use_inaccessible_documents(env: ApiEnv, monkeypatch: pytest.MonkeyPatch) -> None:
    _users(env)
    calls: list[str] = []

    def _no_provider(_settings):  # noqa: ANN001, ANN202
        calls.append("built")
        return None

    monkeypatch.setattr(qa_service, "build_llm_provider", _no_provider)
    with TestClient(app) as client:
        fin1, ops1 = _login(client, "fin1"), _login(client, "ops1")
        secret = _upload(client, fin1, "secret.pdf", "Confidential settlement amount 777000.")

        explicit = client.post("/qa", headers=ops1, json={"question": "settlement amount", "document_ids": [secret]})
        assert explicit.status_code == 404
        assert calls == []  # scope rejected before any model provider is built

        unscoped = client.post("/qa", headers=ops1, json={"question": "settlement amount"})
        assert unscoped.status_code == 409  # nothing accessible to search
        assert calls == []

    with env.session_factory() as session:
        owner = session.scalars(select(Document)).one().owner_user_id
        ops_principal = Principal(user_id="someone-else", username="ops1", role="analyst", department="Operations")
        with pytest.raises(DocumentScopeError):
            retrieve_evidence(session, "settlement", principal=ops_principal)
        fin_principal = Principal(user_id=owner, username="fin1", role="analyst", department="Finance")
        result = retrieve_evidence(session, "settlement", principal=fin_principal)
        assert [e.filename for e in result.evidences] == ["secret.pdf"]


def test_legacy_documents_default_to_admin_only(env: ApiEnv) -> None:
    _users(env)
    with TestClient(app) as client:
        admin = _login(client, "admin")
        doc_id = _upload(client, admin, "legacy.pdf", "Legacy record.")
    with env.session_factory() as session:
        doc = session.get(Document, doc_id)
        doc.owner_user_id = None
        doc.department = None
        doc.access_level = "restricted"
        session.commit()
    with TestClient(app) as client:
        fin1, admin = _login(client, "fin1"), _login(client, "admin")
        assert client.get(f"/documents/{doc_id}", headers=fin1).status_code == 404
        assert client.get(f"/documents/{doc_id}", headers=admin).status_code == 200


def test_investigations_are_private_to_creator_and_admins(env: ApiEnv) -> None:
    _users(env)
    with TestClient(app) as client:
        fin1, fin2, admin = _login(client, "fin1"), _login(client, "fin2"), _login(client, "admin")
        created = client.post("/investigations", headers=fin1, json={"title": "Vendor review"})
        assert created.status_code == 201
        inv_id = created.json()["id"]
        assert client.get(f"/investigations/{inv_id}", headers=fin2).status_code == 404
        assert client.get(f"/investigations/{inv_id}", headers=admin).status_code == 200
        assert client.get("/investigations", headers=fin2).json()["total"] == 0
        assert client.delete(f"/investigations/{inv_id}", headers=fin2).status_code == 404
