"""Live evaluation of retrieval and grounded reasoning on the bundled synthetic PDFs.

Run from ``backend/``::

    python -m evaluation.run_live_eval --retrieval-only          # no model requests, free
    python -m evaluation.run_live_eval --plan                    # show what would be sent
    python -m evaluation.run_live_eval --confirm-paid-requests   # real model requests

Isolation: the run uses a fresh temporary database and upload folder. It never opens the
configured application database or its stored documents. Only the five synthetic sample PDFs and
the inline synthetic scenario texts are processed. Model requests are made only with
``--confirm-paid-requests``, which authorizes sending passages of those synthetic documents to the
configured provider and paying for the requests. The API key comes from the environment/.env
through the normal settings and is never printed or written to a report.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
SAMPLE_DIR = PROJECT_ROOT / "sample_documents"
FACTS_PATH = Path(__file__).resolve().with_name("gold_facts.json")
RESULTS_ROOT = PROJECT_ROOT / "evaluation_results"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evaluation.run_live_eval", description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--retrieval-only", action="store_true", help="Measure retrieval only; makes no model requests.")
    mode.add_argument("--plan", action="store_true", help="Print the planned requests and exit.")
    parser.add_argument(
        "--confirm-paid-requests",
        action="store_true",
        help="Authorize sending synthetic sample passages to the configured model provider and paying for the requests.",
    )
    parser.add_argument("--questions", default=None, help="Comma-separated gold question IDs (default: all 15).")
    parser.add_argument("--scenarios", default=None, help="Comma-separated scenario IDs (default: all; 'none' skips).")
    parser.add_argument("--workdir", default=None, help="Use this empty folder instead of a new temporary one.")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep the temporary database and uploads.")
    parser.add_argument("--output-dir", default=None, help="Report folder (default: <project>/evaluation_results/<UTC time>).")
    return parser.parse_args(argv)


def _isolate_environment(workdir: Path) -> None:
    """Point the application at a throwaway database before any ``app`` module is imported."""
    if any(name == "app" or name.startswith("app.") for name in sys.modules):
        raise RuntimeError("The application was imported before the evaluation database was set.")
    os.environ["EVIDENCEDESK_DATABASE_URL"] = f"sqlite:///{(workdir / 'eval.db').resolve()}"
    os.environ["EVIDENCEDESK_UPLOAD_DIR"] = str((workdir / "uploads").resolve())


def _config_summary(settings: Any) -> dict[str, Any]:
    """Configuration facts that are safe to print: never keys, prompts or document text."""
    return {
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_key_configured": settings.llm_api_key is not None and bool(settings.llm_api_key.get_secret_value().strip()),
        "anthropic_effort": settings.anthropic_effort,
        "llm_max_output_tokens": settings.llm_max_output_tokens,
        "investigation_llm_max_output_tokens": settings.investigation_llm_max_output_tokens,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
    }


def _plan(settings: Any, question_count: int, scenario_count: int) -> dict[str, Any]:
    qa_input = settings.llm_max_context_chunks * settings.chunk_max_tokens
    analysis_input = settings.investigation_max_evidence_chunks * settings.chunk_max_tokens
    thinking = settings.anthropic_thinking_headroom_tokens if settings.llm_provider == "anthropic" else 0
    return {
        "provider_requests": question_count + scenario_count,
        "qa_requests": question_count,
        "analysis_requests": scenario_count,
        "input_tokens_upper_bound": question_count * qa_input + scenario_count * analysis_input,
        "output_tokens_upper_bound": question_count * (settings.llm_max_output_tokens + thinking)
        + scenario_count * (settings.investigation_llm_max_output_tokens + thinking),
        "note": (
            "Upper bounds from configured limits (passages x chunk size, and max output plus thinking headroom). "
            "Actual usage is lower; real usage is recorded in the report. Multiply by your model's per-token prices."
        ),
        "retries": f"up to {settings.llm_max_retries} per request, only for transient failures",
    }


def _pct(block: dict[str, Any]) -> str:
    if block["total"] == 0:
        return "n/a"
    return f"{block['passed']}/{block['total']} ({block['rate']:.0%})"


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# EvidenceDesk evaluation - {report['started_at']}", ""]
    lines += [
        f"Mode: **{report['mode']}**. Corpus: the 5 bundled synthetic PDFs"
        + (" plus inline synthetic scenario texts" if report.get("scenarios") else "")
        + ". Temporary database; the application database was not used.",
        "",
        "```json",
        json.dumps(report["config"], indent=2),
        "```",
        "",
    ]
    retrieval = report["retrieval"]
    lines += ["## Retrieval (no model involved)", ""]
    for name, block in retrieval.items():
        if block.get("skipped"):
            lines.append(f"- **{name}**: not evaluated ({block['skipped']})")
            continue
        lines.append(
            f"- **{name}**: expected source page retrieved for {_pct(block['hit_rate'])}; "
            f"modes observed {block['modes_observed']}; hybrid actually used: {block['hybrid_actually_used']}"
        )
    lines.append("")
    if report.get("embedding"):
        lines += ["Embedding at ingestion: " + json.dumps(report["embedding"]), ""]

    qa = report.get("questions")
    if qa:
        summary = qa["summary"]
        lines += [
            "## Grounded answers (model output)",
            "",
            "Every rate below is a separate measurement. Automatic fact checks are heuristics: **a human must read the answers**.",
            "",
            "| Measure | Result |",
            "|---|---|",
            f"| Retrieval success | {_pct(summary['retrieval_success'])} |",
            f"| Factual correctness (automatic key facts) | {_pct(summary['factual_correctness_auto'])} |",
            f"| Citation validity (IDs supplied, quotes verbatim) | {_pct(summary['citation_validity'])} |",
            f"| Citations cover the expected source document | {_pct(summary['citation_covers_expected_source'])} |",
            f"| Answers with unsupported claims/quotes | {_pct(summary['answers_with_unsupported_claims'])} (total flagged: {summary['unsupported_claim_total']}) |",
            f"| Cross-document reasoning (Q07) | {_pct(summary['cross_document_reasoning'])} |",
            f"| Appropriate refusal (Q12, Q13) | {_pct(summary['appropriate_refusal'])} |",
            f"| False refusals on answerable questions | {_pct(summary['false_refusals'])} |",
            f"| Answer status as expected | {_pct(summary['status_as_expected'])} |",
            "",
        ]
        if qa["aborted"]:
            lines += [f"**Run stopped early:** {qa['aborted']}", ""]
        for error in qa["errors"]:
            lines.append(f"- {error['id']}: {error['error_type']} (HTTP {error['http_status']}): {error['message']}")
        lines += ["", "| Q | status | facts | citations | unsupported | notes |", "|---|---|---|---|---|---|"]
        for score in qa["scores"]:
            notes = []
            if score["missing_fact_groups"]:
                notes.append("missing: " + "; ".join("/".join(g[:2]) for g in score["missing_fact_groups"]))
            if score["forbidden_hits"]:
                notes.append("forbidden pattern matched")
            if score["status_as_expected"] is False:
                notes.append("unexpected status")
            lines.append(
                f"| {score['id']} | {score['answer_status']} | {'pass' if score['factual_auto_pass'] else 'FAIL'} "
                f"| {'valid' if score['citation']['valid'] else 'INVALID'} | {score['unsupported_claims']} | {'; '.join(notes)} |"
            )
        lines += ["", "### Answers for manual review", ""]
        for answer in qa["answers"]:
            lines += [
                f"**{answer['id']}** - {answer['question']}",
                f"- Expected: {answer['expected_answer']}",
                f"- Answer ({answer['answer_status']}): {answer['answer']}",
            ]
            if answer["uncertainty_or_gaps"]:
                lines.append(f"- Gaps: {answer['uncertainty_or_gaps']}")
            lines += [f"- Cited: {', '.join(sorted({c['filename'] + ' ' + c['location'] for c in answer['citations']})) or 'none'}", ""]
        lines += [f"Token usage: {json.dumps(qa['usage'])}", ""]

    scenarios = report.get("scenarios")
    if scenarios:
        lines += [
            "## Investigation scenarios",
            "",
            f"Signals found: {scenarios['summary']['passed']}/{scenarios['summary']['total']} (heuristic; read the findings).",
            "",
        ]
        if scenarios["aborted"]:
            lines += [f"**Run stopped early:** {scenarios['aborted']}", ""]
        for error in scenarios["errors"]:
            lines.append(f"- {error['scenario']}: HTTP {error['http_status']}: {error['message']}")
        for item in scenarios["results"]:
            score = item["score"]
            lines += [
                f"### {item['title']} - {'signals found' if score['passed'] else 'CHECK'}",
                f"- Findings kept: {score['findings_returned']}; rejected by verification: {item['rejected_by_verification']}",
                f"- Expected category: {score['category_ok']}; cites expected documents: {score['cites_expected_documents']}; "
                f"expected keywords: {score['keywords_ok']}; overclaim-free: {score['overclaim_free']}",
            ]
            for finding in item["findings"]:
                lines.append(
                    f"  - [{finding['severity']}/{finding['finding_status']}/{finding['category']}] {finding['title']}"
                    f" (verified: {finding['verification_passed']})"
                )
            lines.append("")
        lines += [f"Token usage: {json.dumps(scenarios['usage'])}", ""]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    workdir_given = args.workdir is not None
    workdir = Path(args.workdir).resolve() if workdir_given else Path(tempfile.mkdtemp(prefix="evidencedesk-eval-"))
    workdir.mkdir(parents=True, exist_ok=True)
    if workdir_given and any(workdir.iterdir()):
        print(f"--workdir {workdir} must be empty.", file=sys.stderr)
        return 2
    (workdir / "uploads").mkdir(exist_ok=True)

    sys.path.insert(0, str(BACKEND_ROOT))
    _isolate_environment(workdir)
    try:
        return _run(args, workdir)
    finally:
        if not args.keep_workdir:
            from app.db import session as db_session

            db_session.engine.dispose()
            shutil.rmtree(workdir, ignore_errors=True)


def _run(args: argparse.Namespace, workdir: Path) -> int:
    from alembic import command
    from alembic.config import Config
    from starlette.testclient import TestClient

    from app.api.deps import get_current_principal
    from app.core.config import settings
    from app.db import session as db_session
    from app.db.session import create_database_engine, create_write_session_factory, get_db
    from app.main import app
    from app.services import document_processing, storage
    from app.services.embeddings import build_embedding_provider
    from evaluation import harness
    from evaluation.scenarios import SCENARIOS
    from evaluation.scoring import aggregate

    gold, facts = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
    if args.questions:
        wanted = {item.strip().upper() for item in args.questions.split(",") if item.strip()}
        unknown = wanted - {q.id for q in gold}
        if unknown:
            print(f"Unknown question IDs: {sorted(unknown)}", file=sys.stderr)
            return 2
        gold = [q for q in gold if q.id in wanted]
    scenarios = list(SCENARIOS)
    if args.scenarios:
        if args.scenarios.strip().lower() == "none":
            scenarios = []
        else:
            wanted_s = {item.strip() for item in args.scenarios.split(",") if item.strip()}
            unknown_s = wanted_s - {s.id for s in SCENARIOS}
            if unknown_s:
                print(f"Unknown scenario IDs: {sorted(unknown_s)}", file=sys.stderr)
                return 2
            scenarios = [s for s in SCENARIOS if s.id in wanted_s]

    config = _config_summary(settings)
    uses_model = not args.retrieval_only
    plan = _plan(settings, len(gold), len(scenarios))
    print("Configuration (no secrets):")
    print(json.dumps(config, indent=2))
    if uses_model:
        print("\nPlanned model requests:")
        print(json.dumps(plan, indent=2))
    if args.plan:
        return 0
    if uses_model:
        if config["llm_provider"] in ("", "none", "disabled"):
            print(
                "\nNo language model is configured. Set LLM_PROVIDER, LLM_MODEL and EVIDENCEDESK_LLM_API_KEY in the "
                "project .env (see .env.example), then rerun. Use --retrieval-only for the free retrieval check.",
                file=sys.stderr,
            )
            return 2
        if not args.confirm_paid_requests:
            print(
                "\nNothing was sent. These requests are billed by your provider and transmit passages of the synthetic "
                "sample documents. Rerun with --confirm-paid-requests to authorize them.",
                file=sys.stderr,
            )
            return 2

    engine = create_database_engine(os.environ["EVIDENCEDESK_DATABASE_URL"])
    resolved = Path(engine.url.database or "").resolve()
    if workdir.resolve() not in resolved.parents:
        print("Refusing to run: the evaluation database is not inside the evaluation folder.", file=sys.stderr)
        return 3
    session_factory = create_write_session_factory(engine)
    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    command.upgrade(cfg, "head")

    storage.PROJECT_ROOT = workdir
    storage.UPLOAD_DIRECTORY = workdir / "uploads"
    document_processing.SessionLocal = session_factory
    db_session.engine = engine

    def _db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_current_principal] = lambda: harness.EVAL_PRINCIPAL

    started = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "started_at": started.strftime("%Y-%m-%d %H:%M:%S UTC"),
        "mode": "retrieval-only" if args.retrieval_only else "live model evaluation",
        "config": config,
        "plan": plan if uses_model else None,
    }
    top_k = min(settings.llm_max_context_chunks, settings.retrieval_default_top_k)
    try:
        with TestClient(app) as client:
            print("\nIngesting the 5 synthetic PDFs into the temporary database...")
            sample_ids, processing = harness.ingest_sample_pdfs(client, SAMPLE_DIR)
            report["embedding"] = harness.embedding_inventory(session_factory, processing)
            embedding_provider = None
            embedding_error = None
            try:
                embedding_provider = build_embedding_provider(settings)
            except Exception as exc:  # noqa: BLE001 - reported, evaluation continues lexically
                embedding_error = str(exc)

            doc_ids = list(sample_ids.values())
            retrieval: dict[str, Any] = {
                "lexical": harness.evaluate_retrieval(
                    session_factory, gold, doc_ids, top_k=top_k, embedding_provider=None
                )
            }
            if embedding_provider is None:
                retrieval["hybrid"] = {
                    "skipped": embedding_error or "EMBEDDING_PROVIDER is 'none'; no vectors were generated"
                }
            else:
                retrieval["hybrid"] = harness.evaluate_retrieval(
                    session_factory, gold, doc_ids, top_k=top_k, embedding_provider=embedding_provider
                )
            report["retrieval"] = retrieval
            lexical_hits = {row["id"]: row["hit"] for row in retrieval["lexical"]["questions"]}
            hybrid_block = retrieval["hybrid"]
            active_hits = (
                {row["id"]: row["hit"] for row in hybrid_block["questions"]}
                if not hybrid_block.get("skipped") and hybrid_block["hybrid_actually_used"]
                else lexical_hits
            )

            if uses_model:
                print(f"Running {len(gold)} grounded questions...")
                result = harness.run_questions(
                    session_factory, gold, facts, doc_ids, retrieval_hits=active_hits
                )
                result["summary"] = aggregate(result["scores"])
                report["questions"] = result
                if scenarios and not result["aborted"]:
                    print(f"Running {len(scenarios)} investigation scenarios...")
                    report["scenarios"] = harness.run_scenarios(client, sample_ids, scenarios)
    finally:
        app.dependency_overrides.clear()
        engine.dispose()

    out_dir = Path(args.output_dir) if args.output_dir else RESULTS_ROOT / started.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    print(f"\nReport written to {out_dir}")
    for name, block in report["retrieval"].items():
        if not block.get("skipped"):
            print(f"  retrieval ({name}): {_pct(block['hit_rate'])}")
    if "questions" in report:
        summary = report["questions"]["summary"]
        print(f"  factual (auto): {_pct(summary['factual_correctness_auto'])}; citations valid: {_pct(summary['citation_validity'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
