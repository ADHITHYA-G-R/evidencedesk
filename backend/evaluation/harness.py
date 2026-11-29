"""Evaluation steps over an isolated, already-migrated EvidenceDesk environment.

The caller (``run_live_eval.py`` or a test) owns environment isolation: a temporary database,
a temporary upload directory and an authenticated ``TestClient``. Nothing here selects a
database, reads credentials or decides whether a paid request is allowed.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.api.qa import _to_qa_response
from app.services.access import Principal
from app.services.extraction import PdfPageLocator
from app.services.llm import LLMError
from app.services.qa import answer_question
from app.services.retrieval import RetrievalMode, retrieve_evidence
from evaluation.scenarios import SCENARIOS, Scenario
from evaluation.scoring import (
    GoldQuestion,
    aggregate,
    parse_gold,
    retrieval_success,
    score_answer,
    score_scenario,
)

EVAL_PRINCIPAL = Principal(user_id=None, username="evaluation", role="admin")
FATAL_STATUSES = frozenset({401, 402, 403, 404})


def load_gold(sample_dir: Path, facts_path: Path) -> tuple[list[GoldQuestion], dict[str, Any]]:
    gold = parse_gold(json.loads((sample_dir / "gold_question_set.json").read_text(encoding="utf-8")))
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    facts = {key: value for key, value in facts.items() if not key.startswith("_")}
    missing = [q.id for q in gold if q.id not in facts]
    if missing:
        raise ValueError(f"gold_facts.json has no entry for {missing}")
    return gold, facts


def load_controls(path: Path) -> tuple[list[GoldQuestion], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = parse_gold(data["questions"])
    missing = [q.id for q in questions if q.id not in data["facts"]]
    if missing:
        raise ValueError(f"{path.name} has no facts for {missing}")
    return questions, dict(data["facts"])


def _citation_excerpt(citation: dict[str, Any]) -> str:
    """The verified supporting quote(s) first; the passage prefix only when no quote verified."""
    quotes = [q["quote"] for q in citation.get("supporting_quotes", []) if q.get("verified") and q.get("quote")]
    return " | ".join(quotes) if quotes else citation["excerpt"][:300]


def ingest_sample_pdfs(client: Any, sample_dir: Path) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Upload and process the bundled PDFs. Returns ``{filename: document_id}`` and process info."""
    pdfs = sorted(sample_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No sample PDFs found in {sample_dir}")
    response = client.post(
        "/documents/batch",
        files=[("files", (pdf.name, pdf.read_bytes(), "application/pdf")) for pdf in pdfs],
    )
    response.raise_for_status()
    ids = {item["filename"]: item["id"] for item in response.json()["uploaded"]}
    info = [_process(client, name, doc_id) for name, doc_id in ids.items()]
    return ids, info


def ingest_text_documents(client: Any, documents: Sequence[tuple[str, str]]) -> dict[str, str]:
    ids: dict[str, str] = {}
    for name, text in documents:
        response = client.post("/documents", files={"file": (name, text.encode("utf-8"), "text/plain")})
        response.raise_for_status()
        ids[name] = response.json()["id"]
        _process(client, name, ids[name])
    return ids


def _process(client: Any, name: str, document_id: str) -> dict[str, Any]:
    response = client.post(f"/documents/{document_id}/process")
    response.raise_for_status()
    body = response.json()
    return {
        "filename": name,
        "chunks": body.get("chunk_count"),
        "embedding_status": body.get("embedding_status"),
        "embedded_chunks": body.get("embedded_chunk_count"),
        "embedding_error": body.get("embedding_error"),
    }


def embedding_inventory(
    session_factory: Callable[[], Session], processing: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Vectors actually stored in the evaluation database, not what a status string claims."""
    from sqlalchemy import func, select

    from app.db.models.chunk import DocumentChunk
    from app.db.models.embedding import ChunkEmbedding

    with session_factory() as session:
        chunks = session.scalar(select(func.count(DocumentChunk.id))) or 0
        vectors = session.scalar(select(func.count(ChunkEmbedding.id))) or 0
        models = sorted(
            {
                f"{provider}:{name} ({version}, dim {dims})"
                for provider, name, version, dims in session.execute(
                    select(
                        ChunkEmbedding.provider,
                        ChunkEmbedding.model_name,
                        ChunkEmbedding.model_version,
                        ChunkEmbedding.dimensions,
                    ).distinct()
                )
            }
        )
    return {
        "chunks": chunks,
        "stored_vectors": vectors,
        "models": models,
        "documents": len(processing),
        "reported_statuses": sorted({str(item["embedding_status"]) for item in processing}),
        "errors": [item["embedding_error"] for item in processing if item["embedding_error"]],
    }


def _pairs(evidences: Sequence[Any]) -> set[tuple[str, int | None]]:
    return {
        (
            ev.filename,
            ev.locator.page_number if isinstance(ev.locator, PdfPageLocator) else None,
        )
        for ev in evidences
    }


def evaluate_retrieval(
    session_factory: Callable[[], Session],
    gold: Sequence[GoldQuestion],
    document_ids: Sequence[str],
    *,
    top_k: int,
    embedding_provider: Any | None,
    context_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieval only (no model). Records whether the expected source pages were retrieved.

    ``hit_rate`` describes the top-``top_k`` candidates. ``strategies`` scores what each context
    selection would send to the model from those same candidates: ``fixed`` (all of them, the
    previous behaviour) and ``adaptive`` (``context_params``, default: the configured settings).
    """
    from app.core.config import settings
    from app.services.retrieval import fixed_context, select_context
    from evaluation.retrieval_metrics import passage_metrics, summarize

    params = context_params or {
        "min_passages": settings.qa_context_min_passages,
        "token_budget": settings.qa_context_token_budget,
        "relative_floor": settings.qa_context_relative_floor,
        "semantic_margin": settings.qa_context_semantic_margin,
    }
    rows: list[dict[str, Any]] = []
    modes: set[str] = set()
    with session_factory() as session:
        for question in gold:
            result = retrieve_evidence(
                session,
                question.question,
                document_ids=list(document_ids),
                top_k=top_k,
                embedding_provider=embedding_provider,
                principal=EVAL_PRINCIPAL,
            )
            modes.add(result.mode.value)
            retrieved = _pairs(result.evidences)
            expected = list(zip(question.source_files, question.source_pages, strict=False))
            strategies = {}
            for name, selection in (
                ("fixed", fixed_context(result.evidences, max_passages=top_k)),
                ("adaptive", select_context(result.evidences, max_passages=top_k, **params)),
            ):
                strategies[name] = passage_metrics(
                    [
                        (ev.filename, ev.locator.page_number if isinstance(ev.locator, PdfPageLocator) else None)
                        for ev in selection.evidences
                    ],
                    [ev.token_count for ev in selection.evidences],
                    [(name_, page) for name_, page in expected],
                )
            rank = None
            if question.source_files and question.source_pages:
                for index, ev in enumerate(result.evidences, start=1):
                    page = ev.locator.page_number if isinstance(ev.locator, PdfPageLocator) else None
                    if (ev.filename, page) in {(f, p) for f in question.source_files for p in question.source_pages}:
                        rank = index
                        break
            rows.append(
                {
                    "id": question.id,
                    "answerability": question.answerability,
                    "hit": retrieval_success(question, retrieved),
                    "first_expected_rank": rank,
                    "expected": [list(item) for item in expected],
                    "retrieved": sorted([name, page] for name, page in retrieved if page is not None),
                    "mode": result.mode.value,
                    "warnings": list(result.warnings),
                    "strategies": strategies,
                }
            )
    scored = [row for row in rows if row["hit"] is not None]
    hits = sum(1 for row in scored if row["hit"])
    return {
        "modes_observed": sorted(modes),
        "hybrid_actually_used": modes == {RetrievalMode.HYBRID.value},
        "hit_rate": {"passed": hits, "total": len(scored), "rate": round(hits / len(scored), 3) if scored else None},
        "context_params": params,
        "strategies": {
            name: summarize([row["strategies"][name] for row in rows]) for name in ("fixed", "adaptive")
        },
        "questions": rows,
    }


def run_questions(
    session_factory: Callable[[], Session],
    gold: Sequence[GoldQuestion],
    facts: dict[str, Any],
    document_ids: Sequence[str],
    *,
    retrieval_hits: dict[str, bool | None] | None = None,
    max_consecutive_failures: int = 3,
) -> dict[str, Any]:
    """One grounded QA request per question; stops early on fatal credential/model errors.

    ``retrieval_hits`` carries each question's result from the separate retrieval pass, so
    retrieval success is never inferred from what the model chose to cite.
    """
    scores: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    usage_total = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    consecutive = 0
    aborted: str | None = None

    for question in gold:
        started = time.monotonic()
        with session_factory() as session:
            try:
                result = answer_question(
                    session,
                    question.question,
                    document_ids=list(document_ids),
                    top_k=None,
                    principal=EVAL_PRINCIPAL,
                )
            except LLMError as exc:
                consecutive += 1
                errors.append(
                    {
                        "id": question.id,
                        "error_type": type(exc).__name__,
                        "http_status": exc.http_status,
                        "message": str(exc),
                    }
                )
                if exc.http_status in FATAL_STATUSES or type(exc).__name__ in {
                    "LLMCredentialsError",
                    "LLMPermissionError",
                    "LLMModelNotFoundError",
                    "LLMBillingError",
                    "LLMUnavailableError",
                }:
                    aborted = f"Stopped after {question.id}: {type(exc).__name__} will not resolve by retrying."
                    break
                if consecutive >= max_consecutive_failures:
                    aborted = f"Stopped after {consecutive} consecutive provider failures."
                    break
                continue
        consecutive = 0
        response = _to_qa_response(result).model_dump(mode="json")
        scored = score_answer(question, facts[question.id], response, None)
        scored["retrieval_success"] = (retrieval_hits or {}).get(question.id)
        scored["seconds"] = round(time.monotonic() - started, 2)
        scores.append(scored)
        answers.append(
            {
                "id": question.id,
                "question": question.question,
                "expected_answer": question.expected_answer,
                "answer": response["answer"],
                "answer_status": response["answer_status"],
                "uncertainty_or_gaps": response["uncertainty_or_gaps"],
                "citations": [
                    {
                        "filename": c["filename"],
                        "location": c["location_label"],
                        "excerpt": _citation_excerpt(c),
                        "quote_verified": bool(c.get("supporting_quotes")),
                    }
                    for c in response["citations"]
                ],
                "claims": [
                    {
                        "text": c["claim_text"],
                        "type": c.get("claim_type"),
                        "status": c.get("status"),
                        "supported": c["supported"],
                        "detail": c.get("detail") or c.get("warning"),
                    }
                    for c in response["claim_checks"]
                ],
                "warnings": response["warnings"],
                "retrieval_mode": response["retrieval_mode"],
                "context": response.get("context"),
            }
        )
        if result.llm_usage:
            usage_total["requests"] += 1
            for key in ("input_tokens", "output_tokens", "thinking_tokens"):
                usage_total[key] += int(result.llm_usage.get(key) or 0)

    return {
        "scores": scores,
        "answers": answers,
        "errors": errors,
        "aborted": aborted,
        "usage": usage_total,
    }


def run_scenarios(
    client: Any,
    sample_ids: dict[str, str],
    scenarios: Sequence[Scenario] = SCENARIOS,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    usage_total = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0}
    aborted: str | None = None

    for scenario in scenarios:
        document_ids = ingest_text_documents(client, scenario.documents)
        for name in scenario.sample_files:
            if name not in sample_ids:
                raise KeyError(f"Scenario {scenario.id} needs sample file {name}")
            document_ids[name] = sample_ids[name]
        created = client.post(
            "/investigations",
            json={"title": f"Evaluation: {scenario.title}", "document_ids": list(document_ids.values())},
        )
        created.raise_for_status()
        investigation_id = created.json()["id"]
        response = client.post(
            f"/investigations/{investigation_id}/analyze", json={"focus": scenario.focus}
        )
        if response.status_code != 200:
            detail = response.json().get("detail") if response.headers.get("content-type", "").startswith("application/json") else None
            errors.append({"scenario": scenario.id, "http_status": response.status_code, "message": detail})
            if response.status_code in FATAL_STATUSES or response.status_code == 503:
                aborted = f"Stopped at scenario {scenario.id}: HTTP {response.status_code} will not resolve by retrying."
                break
            continue
        body = response.json()
        entry = body["entries"][-1]
        findings = body["findings"]
        usage = entry["coverage"].get("provider_usage") or {}
        if usage:
            usage_total["requests"] += 1
            for key in ("input_tokens", "output_tokens", "thinking_tokens"):
                usage_total[key] += int(usage.get(key) or 0)
        results.append(
            {
                "scenario": scenario.id,
                "title": scenario.title,
                "score": score_scenario(scenario.expectations, findings),
                "summary": entry.get("answer"),
                "rejected_by_verification": len(entry["verification"].get("rejected_findings", [])),
                "passages_analyzed": entry["coverage"].get("passages_analyzed"),
                "findings": [
                    {
                        "title": f["title"],
                        "category": f["category"],
                        "severity": f["severity"],
                        "finding_status": f["finding_status"],
                        "verification_passed": f["verification_passed"],
                        "explanation": f["explanation"],
                        "uncertainty": f["uncertainty"],
                        "evidence": [
                            {
                                "role": role,
                                "document": ref["document_filename"],
                                "location": ref["location_label"],
                                "quote": ref["quote"],
                            }
                            for role in ("supporting", "contradicting", "qualifying")
                            for ref in f.get(f"{role}_evidence", [])
                        ],
                        "classification_notes": (f.get("assessment") or {}).get("classification_notes", []),
                    }
                    for f in findings
                ],
            }
        )

    passed = sum(1 for item in results if item["score"]["passed"])
    return {
        "results": results,
        "errors": errors,
        "aborted": aborted,
        "usage": usage_total,
        "summary": {"passed": passed, "total": len(results)},
    }


__all__ = [
    "aggregate",
    "evaluate_retrieval",
    "ingest_sample_pdfs",
    "ingest_text_documents",
    "load_gold",
    "run_questions",
    "run_scenarios",
]
