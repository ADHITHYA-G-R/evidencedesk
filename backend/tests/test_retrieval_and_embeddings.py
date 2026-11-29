"""Tests for lexical FTS5, embedding providers, vector isolation and hybrid RRF retrieval."""

from __future__ import annotations

import hashlib
import itertools
import json
import uuid
from pathlib import Path

import pymupdf
import httpx
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import text

from app.core.config import settings
from app.db.models.document import DocumentStatus
from app.db.session import create_database_engine, create_write_session_factory
from app.services import document_ingestion, document_processing, storage
from app.services.document_management import delete_document_and_file
from app.services.embeddings import (
    EmbeddingCredentialsError,
    EmbeddingDimensionMismatchError,
    EmbeddingGenerationError,
    EmbeddingModelIdentity,
    EmbeddingUnavailableError,
    LocalOnnxEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    build_embedding_provider,
)
from app.services.retrieval import (
    DocumentScopeError,
    InvalidQueryError,
    RetrievalMode,
    build_safe_fts5_query,
    persist_document_embeddings,
    retrieve_evidence,
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text_val in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text_val)
        return doc.tobytes()
    finally:
        doc.close()


@pytest.fixture
def retrieval_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project_root = tmp_path / "proj"
    uploads_dir = project_root / "data" / "uploads"
    uploads_dir.mkdir(parents=True)
    db_path = project_root / "data" / "retrieval.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", uploads_dir)
    monkeypatch.setattr(settings, "embedding_provider", "none")
    monkeypatch.setenv("EVIDENCEDESK_DATABASE_URL", f"sqlite:///{db_path}")

    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    command.upgrade(cfg, "head")

    engine = create_database_engine(f"sqlite:///{db_path}")
    session_factory = create_write_session_factory(engine)
    monkeypatch.setattr(document_processing, "SessionLocal", session_factory)
    try:
        yield project_root, session_factory
    finally:
        engine.dispose()


class _KeywordVectorProvider:
    """Deterministic unit-normalized vectors over keyword buckets for isolated retrieval tests."""

    def __init__(self, *, model_name: str = "test-embed", model_version: str = "1") -> None:
        self._identity = EmbeddingModelIdentity(
            provider="test_stub",
            model_name=model_name,
            model_version=model_version,
            dimensions=4,
        )

    @property
    def identity(self) -> EmbeddingModelIdentity:
        return self._identity

    def embed_texts(self, texts):  # noqa: ANN001, ANN201
        vectors: list[list[float]] = []
        for txt in texts:
            lower = txt.lower()
            vec = np.array(
                [
                    1.0 if ("hotel" in lower or "lodging" in lower or "tier" in lower) else 0.05,
                    1.0 if ("invoice" in lower or "payment" in lower or "30" in lower) else 0.05,
                    1.0 if ("pump" in lower or "cooling" in lower or "kpa" in lower) else 0.05,
                    1.0 if ("ph" in lower or "sample" in lower or "b-01" in lower) else 0.05,
                ],
                dtype=np.float32,
            )
            vec /= float(np.linalg.norm(vec))
            vectors.append([float(v) for v in vec.tolist()])
        return vectors


def test_build_safe_fts5_query_handles_syntax_and_keeps_negations() -> None:
    with pytest.raises(InvalidQueryError):
        build_safe_fts5_query("   ")

    assert build_safe_fts5_query("??? --- ***") is None

    expr = build_safe_fts5_query('Did NOT approve Tier 1 (7,200) * OR "N/A" B-01?')
    assert expr is not None
    assert '"not"' in expr
    assert '"7"' in expr and '"200"' in expr
    assert '"b"' in expr and '"01"' in expr


def test_lexical_retrieval_scope_special_syntax_and_cascade_delete(retrieval_env) -> None:
    _, session_factory = retrieval_env
    with session_factory() as db:
        doc_a = document_ingestion.ingest_uploaded_pdf(
            db,
            pdf_bytes=_make_pdf(["Tier 1 hotel allowance is INR 6,500 before tax."]),
            filename="travel.pdf",
        )
        doc_b = document_ingestion.ingest_uploaded_pdf(
            db,
            pdf_bytes=_make_pdf(["Supplier payment term is 30 calendar days."]),
            filename="supplier.pdf",
        )
        doc_unprocessed = document_ingestion.ingest_uploaded_pdf(
            db,
            pdf_bytes=_make_pdf(["Unprocessed secret draft."]),
            filename="draft.pdf",
        )
        document_processing.process_document(db, doc_a.id)
        document_processing.process_document(db, doc_b.id)

        # Scope restricted to doc_a excludes doc_b and unprocessed doc
        res = retrieve_evidence(
            db,
            'hotel OR supplier * NOT "unprocessed"',
            document_ids=[doc_a.id],
            embedding_provider=None,
        )
        assert res.mode is RetrievalMode.LEXICAL_ONLY
        assert all(ev.document_id == doc_a.id for ev in res.evidences)
        assert any("6,500" in ev.text for ev in res.evidences)

        # Unprocessed document explicitly rejected before retrieval
        with pytest.raises(DocumentScopeError) as exc_info:
            retrieve_evidence(db, "draft", document_ids=[doc_unprocessed.id])
        assert exc_info.value.status_code == 409

        # Missing document returns 404 scope error
        with pytest.raises(DocumentScopeError) as missing_exc:
            retrieve_evidence(db, "hotel", document_ids=[str(uuid.uuid4())])
        assert missing_exc.value.status_code == 404

        # Punctuation-only query returns empty safely
        empty_res = retrieve_evidence(db, "???!!!", document_ids=[doc_a.id])
        assert empty_res.evidences == ()

        # Deleting doc_b removes all FTS5 rows cleanly with zero orphans
        assert delete_document_and_file(db, document_id=doc_b.id) is True
        orphan_fts = db.execute(
            text("SELECT COUNT(*) FROM document_chunks_fts WHERE document_id = :did"),
            {"did": doc_b.id},
        ).scalar()
        assert orphan_fts == 0


def test_openai_compatible_embedding_provider_httpx_and_errors() -> None:
    with pytest.raises(EmbeddingCredentialsError):
        OpenAICompatibleEmbeddingProvider(
            base_url="https://api.example.com/v1",
            model_name="text-embedding-3-small",
            api_key=None,
        )

    def _ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer super-secret-key"
        payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    provider = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1",
        model_name="text-embedding-3-small",
        api_key=SecretStr("super-secret-key"),
        dimensions=3,
        transport=httpx.MockTransport(_ok_handler),
    )
    assert "super-secret-key" not in repr(provider)
    vectors = provider.embed_texts(["first", "second"])
    assert vectors == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    # 401 rejected credentials
    bad_auth = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1",
        model_name="text-embedding-3-small",
        api_key=SecretStr("bad-key"),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(401, json={"error": "unauthorized"})
        ),
    )
    with pytest.raises(EmbeddingCredentialsError):
        bad_auth.embed_texts(["hello"])

    # Dimension mismatch
    mismatch = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1",
        model_name="text-embedding-3-small",
        api_key=SecretStr("key"),
        dimensions=3,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, json={"data": [{"index": 0, "embedding": [0.5, 0.5]}]}
            )
        ),
    )
    with pytest.raises(EmbeddingDimensionMismatchError):
        mismatch.embed_texts(["hello"])

    # Zero-norm vector rejected
    zero_vec = OpenAICompatibleEmbeddingProvider(
        base_url="https://api.example.com/v1",
        model_name="text-embedding-3-small",
        api_key=SecretStr("key"),
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200, json={"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]}]}
            )
        ),
    )
    with pytest.raises(EmbeddingGenerationError):
        zero_vec.embed_texts(["hello"])


def test_local_onnx_embedding_provider_wordpiece_and_missing_dir(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does-not-exist"
    with pytest.raises(EmbeddingUnavailableError):
        LocalOnnxEmbeddingProvider(missing_dir)

    model_dir = tmp_path / "mini-onnx"
    model_dir.mkdir()
    (model_dir / "model.onnx").write_bytes(b"fake-onnx-bytes-for-sha-identity")
    (model_dir / "vocab.txt").write_text(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhotel\ntier\n##s\n",
        encoding="utf-8",
    )
    (model_dir / "config.json").write_text(json.dumps({"hidden_size": 3}), encoding="utf-8")

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeOrtSession:
        def get_inputs(self):  # noqa: ANN201
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

        def run(self, _outputs, feeds):  # noqa: ANN001, ANN201
            ids = feeds["input_ids"]
            batch, seq = ids.shape
            # Produce non-zero deterministic hidden states per token id.
            out = np.zeros((batch, seq, 3), dtype=np.float32)
            out[:, :, 0] = (ids + 1).astype(np.float32)
            out[:, :, 1] = 1.0
            out[:, :, 2] = 0.5
            return [out]

    provider = LocalOnnxEmbeddingProvider(model_dir, session=_FakeOrtSession())
    assert provider.identity.provider == "onnx_local"
    assert provider.identity.dimensions == 3
    assert provider.identity.model_version.startswith("onnx-sha256:")

    vecs = provider.embed_texts(["hotel tiers"])
    assert len(vecs) == 1
    assert len(vecs[0]) == 3
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)


def test_semantic_isolation_hybrid_rrf_and_lexical_fallback(retrieval_env, monkeypatch) -> None:
    _, session_factory = retrieval_env
    emb_v1 = _KeywordVectorProvider(model_name="embed-v1", model_version="1")
    emb_v2 = _KeywordVectorProvider(model_name="embed-v2", model_version="2")

    with session_factory() as db:
        doc1 = document_ingestion.ingest_uploaded_pdf(
            db,
            pdf_bytes=_make_pdf(["Orbital Works lodging allowance for Tier 2 is INR 4,500."]),
            filename="lodging.pdf",
        )
        doc2 = document_ingestion.ingest_uploaded_pdf(
            db,
            pdf_bytes=_make_pdf(["Cooling pump filter differential pressure reached 38 kPa."]),
            filename="incident.pdf",
        )
        document_processing.process_document(db, doc1.id)
        document_processing.process_document(db, doc2.id)

        d1 = db.get(type(doc1), doc1.id)
        d2 = db.get(type(doc2), doc2.id)
        assert d1 is not None and d2 is not None
        assert persist_document_embeddings(db, document=d1, provider=emb_v1) == 1
        assert persist_document_embeddings(db, document=d2, provider=emb_v1) == 1

        # Hybrid works truthfully with emb_v1 ("hotel" maps via semantic cosine even when text uses "lodging")
        hybrid = retrieve_evidence(
            db,
            "hotel lodging allowance",
            embedding_provider=emb_v1,
        )
        assert hybrid.mode is RetrievalMode.HYBRID
        assert hybrid.evidences
        assert hybrid.evidences[0].document_id == doc1.id
        assert "semantic" in hybrid.evidences[0].retrieval_channels

        # Switching to emb_v2 does NOT reuse emb_v1 vectors; falls back cleanly to lexical_only
        fallback = retrieve_evidence(
            db,
            "lodging allowance",
            embedding_provider=emb_v2,
        )
        assert fallback.mode is RetrievalMode.LEXICAL_ONLY
        assert any("lexical-only" in w.lower() for w in fallback.warnings)

        # Unconfigured provider uses lexical_only explicitly
        assert build_embedding_provider(settings) is None
        lex_only = retrieve_evidence(db, "cooling pump 38 kPa", embedding_provider=None)
        assert lex_only.mode is RetrievalMode.LEXICAL_ONLY
        assert lex_only.evidences[0].document_id == doc2.id


_TIED_NAMES = ("delta", "amber", "echo", "bravo", "charlie")


def _build_tied_corpus(root: Path, monkeypatch: pytest.MonkeyPatch, names: list[str]):
    """Ingest identical-template documents whose chunks tie exactly in BM25 and cosine.

    IDs are sequential in ingestion order, so ingesting ``names`` in a different order
    reverses which document has the smaller ID.
    """
    uploads = root / "data" / "uploads"
    uploads.mkdir(parents=True)
    db_path = root / "data" / "tied.db"
    monkeypatch.setenv("EVIDENCEDESK_DATABASE_URL", f"sqlite:///{db_path}")
    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path}")
    command.upgrade(cfg, "head")
    engine = create_database_engine(f"sqlite:///{db_path}")
    session_factory = create_write_session_factory(engine)
    provider = _KeywordVectorProvider()
    ids = itertools.count(1)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "PROJECT_ROOT", root)
        patch.setattr(storage, "UPLOAD_DIRECTORY", uploads)
        patch.setattr(document_processing, "SessionLocal", session_factory)
        patch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(ids)))
        with session_factory() as db:
            for name in [*names, "pump"]:
                text_val = (
                    "Cooling pump differential pressure reached 38 kPa."
                    if name == "pump"
                    else f"{name.title()} Ledger supplier payment term is 30 calendar days."
                )
                doc = document_ingestion.ingest_uploaded_pdf(
                    db, pdf_bytes=_make_pdf([text_val]), filename=f"{name}_terms.pdf"
                )
                document_processing.process_document(db, doc.id)
                stored = db.get(type(doc), doc.id)
                assert stored is not None
                persist_document_embeddings(db, document=stored, provider=provider)
    return engine, session_factory, provider


def test_tied_scores_rank_identically_across_ingestions_and_repeated_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "embedding_provider", "none")
    corpora = [
        _build_tied_corpus(tmp_path / "a", monkeypatch, list(_TIED_NAMES)),
        _build_tied_corpus(tmp_path / "b", monkeypatch, list(reversed(_TIED_NAMES))),
    ]
    query = "supplier payment term 30 days"
    expected = [f"{name}_terms.pdf" for name in sorted(_TIED_NAMES)]
    try:
        for use_semantic in (True, False):
            orders = []
            for _engine, session_factory, provider in corpora:
                with session_factory() as db:
                    for _ in range(3):
                        result = retrieve_evidence(
                            db, query, embedding_provider=provider if use_semantic else None
                        )
                        assert result.mode is (
                            RetrievalMode.HYBRID if use_semantic else RetrievalMode.LEXICAL_ONLY
                        )
                        tied = [ev for ev in result.evidences if ev.filename != "pump_terms.pdf"]
                        assert len({ev.lexical_score for ev in tied}) == 1
                        if use_semantic:
                            assert len({round(ev.semantic_score, 9) for ev in tied}) == 1
                        orders.append([ev.filename for ev in tied])
            assert all(order == expected for order in orders), orders
    finally:
        for engine, _factory, _provider in corpora:
            engine.dispose()
