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
CONTROLS_PATH = Path(__file__).resolve().with_name("control_questions.json")
RESULTS_ROOT = PROJECT_ROOT / "evaluation_results"


def failed_from_report(report_dir: Path) -> tuple[set[str], set[str]]:
    """Question and scenario IDs that failed an automatic check, or errored, in a previous report.

    Reports written before claim-level scoring are read with the same rules; missing keys count
    as not failed, so nothing is rerun on a guess.
    """
    from evaluation.scoring import failed_question

    report = json.loads((report_dir / "report.json").read_text(encoding="utf-8"))
    questions: set[str] = set()
    block = report.get("questions") or {}
    for score in block.get("scores", []):
        if failed_question(score):
            questions.add(score["id"])
    questions |= {error["id"] for error in block.get("errors", [])}
    scenarios: set[str] = set()
    sblock = report.get("scenarios") or {}
    for item in sblock.get("results", []):
        if not item["score"].get("passed"):
            scenarios.add(item["scenario"])
    scenarios |= {error["scenario"] for error in sblock.get("errors", [])}
    return questions, scenarios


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
    parser.add_argument(
        "--question-set",
        choices=("gold", "controls", "all"),
        default="gold",
        help="gold: the original 15 questions (default); controls: added control questions; all: both.",
    )
    parser.add_argument("--questions", default=None, help="Comma-separated question IDs from the chosen set.")
    parser.add_argument(
        "--scenarios",
        default=None,
        help="Comma-separated scenario IDs (default: all; 'none' skips; 'priority' runs the targeted set).",
    )
    parser.add_argument(
        "--only-failed",
        default=None,
        metavar="REPORT_DIR",
        help="Rerun only the questions and scenarios that failed an automatic check (or errored) in that report.",
    )
    parser.add_argument(
        "--distractors",
        action="store_true",
        help="With --retrieval-only: add the synthetic distractor documents (evaluation/distractor_corpus.py).",
    )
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


def _plan(settings: Any, questions: list[Any], scenarios: list[Any]) -> dict[str, Any]:
    """Token estimate built from the real prompts, schemas and questions, not just passage text.

    The baseline planner counted passages only (88,000 tokens) while the run recorded 99,791:
    instructions, the output schema, evidence wrappers and questions were missing. Counts use the
    local cl100k tokenizer, which is not the provider's tokenizer, so they remain estimates.
    """
    import json as _json

    from app.services.investigation_analysis import ANALYSIS_OUTPUT_SCHEMA, build_analysis_prompts
    from app.services.llm import GROUNDED_ANSWER_SCHEMA, PromptEvidenceItem, build_grounded_prompts
    from app.services.tokenization import get_default_tokenizer

    tokenizer = get_default_tokenizer()
    probe = PromptEvidenceItem(
        evidence_id="E10",
        document_id="00000000-0000-0000-0000-000000000000",
        filename="05_field_study_edge_cases.pdf",
        location_label="page 12",
        section_label="Section heading > Subsection",
        text="",
    )
    qa_system, qa_user_one = build_grounded_prompts(question="", evidence_items=[probe])
    _, qa_user_none = build_grounded_prompts(question="", evidence_items=[])
    wrapper = tokenizer.count(qa_user_one) - tokenizer.count(qa_user_none)
    qa_fixed = tokenizer.count(qa_system) + tokenizer.count(qa_user_none)
    qa_schema = tokenizer.count(_json.dumps(GROUNDED_ANSWER_SCHEMA))
    qa_passages = min(settings.llm_max_context_chunks, settings.retrieval_default_top_k)
    qa_per_passage = settings.chunk_max_tokens + wrapper
    question_tokens = sum(tokenizer.count(q.question) for q in questions)
    qa_instructions = len(questions) * (qa_fixed + qa_schema)
    qa_passage_max = len(questions) * qa_passages * qa_per_passage

    an_passages = settings.investigation_max_evidence_chunks
    an_instructions = 0
    for scenario in scenarios:
        system, user = build_analysis_prompts([], max_findings=settings.investigation_max_findings, focus=scenario.focus)
        an_instructions += tokenizer.count(system) + tokenizer.count(user)
    an_instructions += len(scenarios) * tokenizer.count(_json.dumps(ANALYSIS_OUTPUT_SCHEMA))
    an_passage_max = len(scenarios) * an_passages * (settings.chunk_max_tokens + wrapper)

    thinking = settings.anthropic_thinking_headroom_tokens if settings.llm_provider == "anthropic" else 0
    fixed = qa_instructions + question_tokens + an_instructions
    return {
        "provider_requests": len(questions) + len(scenarios),
        "qa_requests": len(questions),
        "analysis_requests": len(scenarios),
        "input_tokens_estimate": {
            "instructions_schemas_and_questions": fixed,
            "passages_at_configured_maximum": qa_passage_max + an_passage_max,
            "total_at_configured_maximum": fixed + qa_passage_max + an_passage_max,
        },
        "output_tokens_upper_bound": len(questions) * (settings.llm_max_output_tokens + thinking)
        + len(scenarios) * (settings.investigation_llm_max_output_tokens + thinking),
        "estimate_method": (
            "Local cl100k tokenizer applied to the actual system prompts, output schemas, evidence wrappers and "
            f"questions, plus up to {qa_passages} passages per question and {an_passages} per analysis at "
            f"{settings.chunk_max_tokens} tokens each. The provider tokenizes differently, so treat every figure as "
            "approximate."
        ),
        "not_included": [
            "tokens the provider adds for structured-output enforcement (the schema text is counted once as input)",
            f"retries (up to {settings.llm_max_retries} per request, only for transient failures)",
        ],
        "note": (
            "Short documents and adaptive context selection send fewer passages than the maximum, so actual input is "
            "usually below the total. Real usage is recorded in the report; multiply by your model's per-token prices."
        ),
    }


def _pct(block: dict[str, Any]) -> str:
    if block["total"] == 0:
        return "n/a"
    return f"{block['passed']}/{block['total']} ({block['rate']:.0%})"


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# EvidenceDesk evaluation - {report['started_at']}", ""]
    distractors = (report.get("corpus") or {}).get("distractor_documents", 0)
    lines += [
        f"Mode: **{report['mode']}**. Corpus: the 5 bundled synthetic PDFs"
        + (f" plus {distractors} synthetic distractor documents" if distractors else "")
        + (" plus inline synthetic scenario texts" if report.get("scenarios") else "")
        + ". Temporary database; the application database was not used.",
        "",
        "```json",
        json.dumps(report["config"], indent=2),
        "```",
        "",
    ]
    if report.get("rerun_of"):
        lines += [f"Selective rerun of the failed items in `{report['rerun_of']}`.", ""]
    plan = report.get("plan")
    if plan:
        estimate = plan["input_tokens_estimate"]
        lines += [
            "Pre-run input estimate (approximate, local tokenizer): "
            f"{estimate['total_at_configured_maximum']:,} tokens at the configured maximum context "
            f"({estimate['instructions_schemas_and_questions']:,} instructions, schemas and questions; "
            f"{estimate['passages_at_configured_maximum']:,} passages). Not included: "
            + "; ".join(plan["not_included"])
            + ".",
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
    strategy_rows = [
        (name, label, block["strategies"][label])
        for name, block in retrieval.items()
        if not block.get("skipped") and block.get("strategies")
        for label in ("fixed", "adaptive")
    ]
    if strategy_rows:
        lines += [
            "Context sent to the model, fixed top-k versus adaptive selection (page-level relevance; MRR, nDCG and "
            "precision are means over questions with expected pages; coverage counts those questions):",
            "",
            "| Retrieval | Context | MRR | nDCG | Precision | All pages covered | All sources covered | Mean passages | Mean tokens |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, label, s in strategy_rows:
            n = s["questions_with_expected_pages"]
            lines.append(
                f"| {name} | {label} | {s['mrr']} | {s['ndcg']} | {s['precision']} | {s['all_pages_covered']}/{n} "
                f"| {s['all_sources_covered']}/{n} | {s['mean_passages']} | {s['mean_context_tokens']} |"
            )
        lines += ["", "Adaptive parameters: " + json.dumps(next(iter(retrieval.values())).get("context_params")), ""]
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
            f"| Quote validity (IDs supplied, quotes verbatim) | {_pct(summary['citation_validity'])} |",
            f"| Claim support (every claim passed its deterministic check; not semantic entailment) | {_pct(summary['claim_support'])} |",
            f"| Citations cover the expected source document | {_pct(summary['citation_covers_expected_source'])} |",
            f"| Answers with unsupported claims/quotes | {_pct(summary['answers_with_unsupported_claims'])} (total flagged: {summary['unsupported_claim_total']}) |",
            f"| Cross-document reasoning | {_pct(summary['cross_document_reasoning'])} |",
            f"| Documented missing value reported (e.g. 'N/A' in the source) | {_pct(summary['documented_missing_value_reported'])} |",
            f"| Appropriate refusal (no answer in the documents) | {_pct(summary['appropriate_refusal'])} |",
            f"| False refusals on answerable questions | {_pct(summary['false_refusals'])} |",
            f"| Answer status as expected | {_pct(summary['status_as_expected'])} |",
            "",
        ]
        if qa["aborted"]:
            lines += [f"**Run stopped early:** {qa['aborted']}", ""]
        for error in qa["errors"]:
            lines.append(f"- {error['id']}: {error['error_type']} (HTTP {error['http_status']}): {error['message']}")
        lines += [
            "",
            "| Q | kind | status | facts | quotes | claims supported | unsupported | notes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for score in qa["scores"]:
            notes = []
            if score["missing_fact_groups"]:
                notes.append("missing: " + "; ".join("/".join(g[:2]) for g in score["missing_fact_groups"]))
            if score["forbidden_hits"]:
                notes.append("forbidden pattern matched")
            if score["status_as_expected"] is False:
                notes.append("unexpected status")
            if score.get("false_refusal"):
                notes.append("false refusal")
            claims = score.get("claim_support") or {}
            claim_cell = (
                f"{claims['claims'] - claims['unsupported']}/{claims['claims']}" if claims.get("claims") else "none"
            )
            lines.append(
                f"| {score['id']} | {score.get('answer_kind', score['answerability'])} | {score['answer_status']} "
                f"| {'pass' if score['factual_auto_pass'] else 'FAIL'} "
                f"| {'valid' if score['citation']['valid'] else 'INVALID'} | {claim_cell} "
                f"| {score['unsupported_claims']} | {'; '.join(notes)} |"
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
            lines.append(
                f"- Cited: {', '.join(sorted({c['filename'] + ' ' + c['location'] for c in answer['citations']})) or 'none'}"
            )
            for claim in answer.get("claims", []):
                if not claim["supported"]:
                    lines.append(f"- Unsupported claim ({claim['status']}): {claim['text']} - {claim['detail'] or ''}")
            lines.append("")
        lines += [f"Token usage: {json.dumps(qa['usage'])}", ""]

    scenarios = report.get("scenarios")
    if scenarios:
        lines += [
            "## Investigation scenarios",
            "",
            f"Scenarios passed: {scenarios['summary']['passed']}/{scenarios['summary']['total']} (heuristic; read the findings). "
            "Issue scenarios pass when the problem is detected; negative controls pass when no actionable risk is "
            "raised (an exception, resolved or informational note, or no finding at all).",
            "",
        ]
        if scenarios["aborted"]:
            lines += [f"**Run stopped early:** {scenarios['aborted']}", ""]
        for error in scenarios["errors"]:
            lines.append(f"- {error['scenario']}: HTTP {error['http_status']}: {error['message']}")
        for item in scenarios["results"]:
            score = item["score"]
            outcome = score.get("outcome", "detected" if score["passed"] else "missed")
            lines += [
                f"### {item['title']} - {outcome.replace('_', ' ')} ({'pass' if score['passed'] else 'CHECK'})",
                f"- Expected: {score.get('expected_outcome', 'issue').replace('_', ' ')}",
                f"- Findings kept: {score['findings_returned']}; rejected by verification: {item['rejected_by_verification']}",
                f"- Expected category: {score['category_ok']}; cites expected documents: {score['cites_expected_documents']}; "
                f"expected keywords: {score['keywords_ok']}; overclaim-free: {score['overclaim_free']}",
            ]
            if score.get("overflagged_findings"):
                lines.append(f"- Over-flagged: {'; '.join(score['overflagged_findings'])}")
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
    from app.db import session as db_session

    # Created at import against the evaluation database and used by the startup schema check;
    # an undisposed pool keeps eval.db open, which on Windows blocks deleting the folder.
    import_time_engine = db_session.engine
    try:
        return _run(args, workdir)
    finally:
        if not args.keep_workdir:
            db_session.engine.dispose()
            import_time_engine.dispose()
            shutil.rmtree(workdir, ignore_errors=True)
            if workdir.exists():
                print(
                    f"Warning: the temporary evaluation folder {workdir} could not be fully deleted "
                    "(synthetic data only); delete it manually.",
                    file=sys.stderr,
                )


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
    from evaluation.scenarios import PRIORITY_SCENARIOS, SCENARIOS
    from evaluation.scoring import aggregate

    if args.distractors and not args.retrieval_only:
        print("--distractors is only available with --retrieval-only.", file=sys.stderr)
        return 2
    gold: list[Any] = []
    facts: dict[str, Any] = {}
    if args.question_set in ("gold", "all"):
        gold_q, gold_f = harness.load_gold(SAMPLE_DIR, FACTS_PATH)
        gold, facts = gold + gold_q, {**facts, **gold_f}
    if args.question_set in ("controls", "all"):
        control_q, control_f = harness.load_controls(CONTROLS_PATH)
        gold, facts = gold + control_q, {**facts, **control_f}
    scenarios = list(SCENARIOS)

    rerun_of: str | None = None
    if args.only_failed:
        if args.questions or args.scenarios:
            print("--only-failed cannot be combined with --questions or --scenarios.", file=sys.stderr)
            return 2
        try:
            failed_q, failed_s = failed_from_report(Path(args.only_failed))
        except (OSError, ValueError, KeyError) as exc:
            print(f"Could not read the previous report: {exc}", file=sys.stderr)
            return 2
        rerun_of = str(Path(args.only_failed))
        gold = [q for q in gold if q.id in failed_q]
        scenarios = [s for s in scenarios if s.id in failed_s]
        print(f"Rerunning failed items from {rerun_of}: questions {sorted(failed_q)}, scenarios {sorted(failed_s)}")
    if args.questions:
        wanted = {item.strip().upper() for item in args.questions.split(",") if item.strip()}
        unknown = wanted - {q.id for q in gold}
        if unknown:
            print(f"Unknown question IDs: {sorted(unknown)}", file=sys.stderr)
            return 2
        gold = [q for q in gold if q.id in wanted]
    if args.scenarios:
        choice = args.scenarios.strip().lower()
        if choice == "none":
            scenarios = []
        else:
            wanted_s = set(PRIORITY_SCENARIOS) if choice == "priority" else {
                item.strip() for item in args.scenarios.split(",") if item.strip()
            }
            unknown_s = wanted_s - {s.id for s in SCENARIOS}
            if unknown_s:
                print(f"Unknown scenario IDs: {sorted(unknown_s)}", file=sys.stderr)
                return 2
            scenarios = [s for s in SCENARIOS if s.id in wanted_s]

    config = _config_summary(settings)
    uses_model = not args.retrieval_only
    plan = _plan(settings, gold, scenarios)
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
        if os.environ.get("EVIDENCEDESK_BLOCK_PAID_REQUESTS") == "1":
            print(
                "\nNothing was sent: EVIDENCEDESK_BLOCK_PAID_REQUESTS=1 is set (the test suite sets it so that no test "
                "can reach a real provider through the project .env).",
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
        "question_set": args.question_set,
        "rerun_of": rerun_of,
    }
    top_k = min(settings.llm_max_context_chunks, settings.retrieval_default_top_k)
    try:
        with TestClient(app) as client:
            print("\nIngesting the 5 synthetic PDFs into the temporary database...")
            sample_ids, processing = harness.ingest_sample_pdfs(client, SAMPLE_DIR)
            doc_ids = list(sample_ids.values())
            report["corpus"] = {"sample_pdfs": len(sample_ids), "distractor_documents": 0}
            if args.distractors:
                from evaluation.distractor_corpus import distractor_documents

                documents = distractor_documents()
                print(f"Ingesting {len(documents)} synthetic distractor documents...")
                doc_ids += list(harness.ingest_text_documents(client, documents).values())
                report["corpus"]["distractor_documents"] = len(documents)
            report["embedding"] = harness.embedding_inventory(session_factory, processing)
            report["embedding"]["documents"] = len(doc_ids)
            embedding_provider = None
            embedding_error = None
            try:
                embedding_provider = build_embedding_provider(settings)
            except Exception as exc:  # noqa: BLE001 - reported, evaluation continues lexically
                embedding_error = str(exc)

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
