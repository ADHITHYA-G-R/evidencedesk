# EvidenceDesk

An evidence-grounded document intelligence and investigation platform powered by Retrieval-Augmented Generation (RAG).

EvidenceDesk lets investigators upload PDF, Word (DOCX), Excel (XLSX), CSV and plain-text documents, process them into provenance-verified blocks and passages, search them with lexical BM25 (SQLite FTS5) and optional semantic vector retrieval, ask natural-language questions backed by exact source citations, and run bounded "Analyse documents" reviews that produce verified, cited findings for human review.

## Architecture

```text
backend/
    alembic/                     # Schema migrations (head: 0006_finding_classification)
    app/
        main.py                  # FastAPI app, lifespan schema check, localhost CORS
        cli.py                   # create-user, config-check, list-models, embed-missing
        core/config.py           # Pydantic Settings (.env at project root)
        api/
            auth.py, users.py    # Bearer sessions, admin user management
            documents.py         # Upload, batch upload, list, evidence, process, access, delete
            qa.py                # Grounded question answering (POST /qa)
            investigations.py    # Investigations, questions, analysis, findings, reports
            system.py            # /system/status, /overview (no secrets)
        db/models/               # Documents, blocks, chunks, embeddings, users, sessions, investigations
        services/
            extraction/          # PDF, DOCX, XLSX, CSV, TXT extractors (no formula/macro/link execution)
            chunking/            # Span-first chunking with exact character offsets
            retrieval/           # Access-scoped FTS5 BM25, SQLite cosine, RRF hybrid, adaptive context selection
            access.py, auth.py   # Deny-by-default document access, password hashing, sessions
            qa.py                # Grounded QA + quote, claim and calculation verification
            calculations.py      # Deterministic, bounded arithmetic checks for derived numbers
            investigations.py    # Snapshots, bounded analysis, reports
            investigation_analysis.py  # Finding verification, relationship-based classification, severity calibration
    evaluation/                  # Live evaluation harness, scoring, scenarios, control questions, distractor corpus
    tests/                       # Regression, migration, access, investigation, security and contract tests
frontend/                        # Next.js 16 App Router client (TypeScript, Tailwind CSS 4)
    src/lib/api.ts               # Typed client for every backend endpoint the UI uses
    src/app/                     # Overview, documents, evidence viewer, investigations, findings, report, settings
```

## Technology Stack

- **Backend:** Python 3.14, FastAPI, Uvicorn, SQLAlchemy 2, Alembic
- **Extraction & Chunking:** PyMuPDF, standard-library OOXML/CSV parsing (`zipfile`, `xml`, `csv`), `tiktoken`, `regex`
- **Storage & Retrieval:** SQLite (WAL, FTS5 `porter unicode61`), `numpy`, optional `onnxruntime`
- **Model Providers (optional):** Anthropic Claude (native Messages API) and OpenAI-compatible HTTP endpoints, both via `httpx`; local ONNX embeddings
- **Frontend:** Node.js ≥ 22.11, Next.js 16.4.6, React 19.3.1, Tailwind CSS 4.3.3, lucide-react

## Supported Formats

| Format | Notes |
|---|---|
| PDF | Text layer only; scanned pages are not OCR'd. Tables drawn with ruling lines are additionally rendered as table blocks (each cell paired with its column header, cell text clipped from the page and checked against the page text). Table citations locate the page only, not cell coordinates; merged cells appear as `[merged cell]`; tables without ruling lines stay plain page text; detection is skipped for PDFs over 200 pages |
| DOCX | Paragraphs, headings, tables; macros, fields and external links are never executed or followed |
| XLSX | Cached cell values only; formulas are never evaluated and external links are ignored; rows paired with headers |
| CSV | UTF-8 (BOM tolerated); rows paired with headers |
| TXT | UTF-8 |

Deferred: PowerPoint, legacy Office (`.doc`, `.xls`, `.ppt`), e-mail, and OCR for scanned images.

## Authentication and Access

- Server-issued bearer sessions (`POST /auth/login`); every data endpoint requires authentication.
- Roles: `admin` (manages users, sees every document and investigation) and `analyst`.
- Document visibility: `restricted` (owner and admins), `department` (members of the named department), `organization` (all signed-in users). Documents that existed before migration 0005 become `restricted` with no owner, so only administrators can see them until an admin changes their visibility.
- Investigations are private to their owner (and admins). Evidence from documents a user can no longer access is redacted in their view.
- Inaccessible resources return `404`, so their existence is not disclosed.

## What Is Verified, and What Is Not

Every model output passes deterministic checks before it is stored. They establish **provenance**, not truth.

**Answers.** The model declares each material claim with a type and its own evidence:

| Claim type | What is checked | Status when it passes |
|---|---|---|
| Documented fact | Each quote occurs verbatim in the cited passage (exact offsets); numbers and dates in the claim occur in that claim's own evidence; wording overlaps; negation agrees (for example "approved" vs "not approved") | `quote_verified` |
| Calculation | Declared as one of `add`, `subtract`, `multiply`, `divide`, `percentage_change`, `percentage_of` (at most 6 operands; nothing is parsed or executed); every operand quoted verbatim from evidence; units compatible; the declared result recomputes exactly at its own precision | `calculation_verified` |
| Inference | Labelled as an inference and anchored to cited evidence; its reasoning is **not** verifiable | `inference_declared` |
| Uncertainty / missing evidence | May not introduce values absent from the passages | `gap_statement` |

Failures are recorded as `unsupported`, `invalid_evidence`, `irrelevant_evidence`, `polarity_conflict` or `calculation_failed`. The UI shows per-claim results and a summary such as "3/3 quotes found verbatim · 1/1 calculations recomputed · meaning not machine-verified". **Semantic entailment is never verified automatically**; a verified quote proves the text exists, not that the answer interprets it correctly. Citations display the verified quote first, then the surrounding passage.

**Findings** (from "Analyse documents") carry one of seven classifications:

| Classification | Risk? | Meaning |
|---|---|---|
| Confirmed contradiction | yes | Incompatible statements about the same subject, scope and period; both operative; nothing in the documents resolves it |
| Potential risk | yes | Evidence suggests a risk but does not prove it |
| Inference | yes | Interpretation beyond what the passages state |
| Evidence gap | yes | Something referenced was not found in the analysed passages (absence is not proof) |
| Contractual exception | no | A specific term deliberately departs from a general rule |
| Resolved difference | no | An amendment, supersession or precedence clause resolves the difference |
| Informational | no | Noteworthy fact without risk (for example a proposal that was not adopted) |

The model must answer a relationship assessment (same subject? same scope? periods overlap? both operative? specific exception? superseded? resolved?) before claiming a contradiction; deterministic rules then downgrade contradictions that the assessment shows are exceptions, drafts or resolved. A finding is classified as a contractual exception or resolved difference only if a **verified qualifying quote** (the exception, amendment or precedence clause itself) is attached; otherwise it stays a potential risk. This prevents a document from talking its own conflict away. Severity is capped per classification (non-risk classifications are always `info`), duplicates are merged, and no counter-evidence is invented: qualifying evidence is empty when none exists. Non-risk findings never use warning colours and are not counted as risks on the overview.

**Context size.** Questions send the strongest retrieved passages first (always at least `QA_CONTEXT_MIN_PASSAGES`) and add further passages only while they are strong relative matches within `QA_CONTEXT_TOKEN_BUDGET`. Each answer records how many passages were retrieved, sent and dropped.

## Setup & Database Migration (PowerShell)

SQLite URLs must use an **absolute** path; relative paths are rejected because they would depend on the working directory. Without `EVIDENCEDESK_DATABASE_URL` the backend uses `<project>/data/evidencedesk.db`, but Alembic always requires the variable so that migrations never target a database by accident.

Back up the database, then migrate:

```powershell
cd backend
Copy-Item ..\data\evidencedesk.db ("..\data\evidencedesk.backup-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".db")
$env:EVIDENCEDESK_DATABASE_URL = "sqlite:///" + (Resolve-Path ..\data\evidencedesk.db).Path.Replace('\', '/')
..\venv\Scripts\python.exe -m alembic upgrade head
..\venv\Scripts\python.exe -m app.cli config-check   # effective settings and their sources; never prints secrets
```

Migration `0006_finding_classification` only adds: it allows the three new classifications, the `info` severity and the `qualifying` evidence role, and adds an `assessment_json` column (default `{}`). Because SQLite cannot alter CHECK constraints, it rebuilds the findings and evidence-snapshot tables and copies every row; existing findings keep their classification and display without an assessment. Take the backup above first. The server refuses to start against a database that is not at the head revision; restart any running backend after migrating.

Create the first administrator (prompts for the password; minimum 10 characters):

```powershell
..\venv\Scripts\python.exe -m app.cli create-user --username admin --role admin --display-name "Administrator"
```

Analysts can then be created from **Settings & status** in the web app, or with `--role analyst --department "Finance"`.

## Configuration (`.env` at Project Root)

Process environment variables take precedence over `.env`, which takes precedence over built-in defaults. **Do not commit secrets.**

| Variable | Default | Notes |
|---|---|---|
| `EVIDENCEDESK_ENV_FILE` | unset (`<project>/.env`) | Process environment only. Selects a different dotenv file, or `none` to read none; precedence is unchanged. The test suite sets `none` |
| `EVIDENCEDESK_DATABASE_URL` | `<project>/data/evidencedesk.db` (required for Alembic) | SQLite URL with an absolute path, e.g. `sqlite:///D:/EvidenceDesk/data/evidencedesk.db` |
| `EVIDENCEDESK_UPLOAD_DIR` | `<project>/data/uploads` | Directory for stored uploads; a relative value resolves against the project root, not the working directory |
| `MAX_UPLOAD_BYTES` | `10485760` | Per-file upload limit |
| `EMBEDDING_PROVIDER` | `none` | `none`, `openai_compatible`, or `onnx_local`. Claude is not an embedding provider |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible `/embeddings` base URL |
| `EVIDENCEDESK_EMBEDDING_API_KEY` | `None` | API key for remote embedding endpoints (`SecretStr`) |
| `EMBEDDING_MODEL` | `None` | Embedding model identifier |
| `EMBEDDING_MODEL_VERSION` | `1` | Version tag isolating persisted vectors |
| `EMBEDDING_DIMENSIONS` | `None` | Optional fixed expected embedding dimension |
| `ONNX_EMBEDDING_MODEL_DIR` | `None` | Local folder containing `model.onnx` + `vocab.txt` (+ pooling config) when `onnx_local`. Relative paths resolve against the project root |
| `ONNX_EMBEDDING_MAX_LENGTH` | model default | Optional token limit; capped by the model's own limit |
| `LLM_PROVIDER` | `none` | `none`, `anthropic`, or `openai_compatible` |
| `EVIDENCEDESK_LLM_API_KEY` | `None` | API key for the chosen provider (`SecretStr`; backend only, never returned by any endpoint) |
| `LLM_MODEL` | `None` | Model identifier. For `anthropic` there is deliberately no default; choose one from `list-models` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible `/chat/completions` base URL (ignored for `anthropic`) |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | Must be `https`, except for a loopback address |
| `ANTHROPIC_API_VERSION` | `2026-10-21` | Sent as the `anthropic-version` header |
| `ANTHROPIC_WORKSPACE_ID` | `None` | Sent as `anthropic-workspace-id`; only for keys not tied to one workspace |
| `ANTHROPIC_EFFORT` | `None` | `low`, `medium`, `high`, `xhigh` or `max`; unset uses the model default |
| `ANTHROPIC_THINKING` | `None` | Optional thinking mode: `adaptive`, `between_tools` or `disabled`. Some models reject `disabled`, so leave unset unless needed |
| `ANTHROPIC_THINKING_HEADROOM_TOKENS` | `8000` | Extra output tokens permitted for thinking (they count toward `max_tokens`) |
| `ANTHROPIC_STRUCTURED_OUTPUTS` | `true` | Use native JSON-schema structured outputs |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-request timeout. Read timeouts are never retried, to avoid paying twice |
| `LLM_MAX_RETRIES` | `2` | Retries for connection errors and 429/500/503/529 only |
| `LLM_RETRY_MAX_WAIT_SECONDS` | `20` | Longer `retry-after` values are not waited out; they are returned to the caller |
| `LLM_TEMPERATURE` | `0.0` | Used by `openai_compatible` only. The Anthropic provider sends no sampling parameters |
| `LLM_MAX_OUTPUT_TOKENS` | `1000` | Max completion tokens for question answering |
| `LLM_MAX_CONTEXT_CHUNKS` | `8` | Upper bound on evidence chunks sent per question |
| `QA_CONTEXT_STRATEGY` | `adaptive` | `adaptive` sends only strong passages (below); `fixed` sends all top candidates up to `LLM_MAX_CONTEXT_CHUNKS` |
| `QA_CONTEXT_MIN_PASSAGES` | `3` | Passages always sent (the strongest ones) |
| `QA_CONTEXT_TOKEN_BUDGET` | `3000` | Token budget for the passages added beyond the minimum |
| `QA_CONTEXT_RELATIVE_FLOOR` | `0.30` | A passage is strong if its lexical score is at least this fraction of the best one... |
| `QA_CONTEXT_SEMANTIC_MARGIN` | `0.06` | ...or its semantic similarity is within this margin of the best one |
| `AUTH_SESSION_HOURS` | `12` | Bearer session lifetime |
| `AUTH_MAX_FAILED_LOGINS` | `5` | Failed attempts before a temporary lockout |
| `AUTH_LOCKOUT_SECONDS` | `300` | Lockout duration |
| `INVESTIGATION_MAX_QUERIES` | `10` | Local search probes per analysis run (includes counter-evidence probes; no model cost) |
| `INVESTIGATION_MAX_EVIDENCE_CHUNKS` | `14` | Passages sent to the model per analysis run |
| `INVESTIGATION_MAX_FINDINGS` | `12` | Findings accepted per analysis run |
| `INVESTIGATION_LLM_MAX_OUTPUT_TOKENS` | `2500` | Max completion tokens for analysis |
| `CORS_ALLOW_ORIGINS` | `["http://localhost:3000","http://127.0.0.1:3000"]` | JSON list of allowed frontend origins |

When `EMBEDDING_PROVIDER=none`, retrieval runs explicitly in lexical-only BM25 mode and the UI says so. When `LLM_PROVIDER=none`, questions and analysis return HTTP `503`; nothing is fabricated.

## Using Claude

EvidenceDesk calls the Anthropic Messages API (`POST /v1/messages`) from the backend. The browser never sees the key and no endpoint returns it.

1. Copy `.env.example` to `.env` in the project root (it is gitignored) and set `EVIDENCEDESK_LLM_API_KEY=` in that file yourself. Do not paste the key into chat, code, the frontend, or reports.
2. List the models your key can actually use. This calls the free Models API and costs nothing:

   ```powershell
   cd backend
   ..\venv\Scripts\python.exe -m app.cli list-models
   ```

3. Set `LLM_MODEL` to an ID from that list. Anthropic's documentation recommends Claude Sonnet 5.5 (`claude-sonnet-5-5`) as the Sonnet to start with, but that has not been confirmed against any specific account, which is why there is no built-in default. Administrators can also check access from **Settings & status**.
4. Start the backend. **Settings & status** should show provider `anthropic` with the key reported only as configured or not.

Notes:

- Answers and analyses use native structured outputs. A refusal, a truncated response (`max_tokens`) or malformed output is reported as an error; the application never turns it into a finding.
- Provider failures are reported with a specific message. HTTP status to the client: `429` rate limit (with `Retry-After`), `503` provider unavailable, overloaded or model not found, `504` timeout, and `502` for rejected credentials, missing permission, billing or spend limits, refusals, truncated or malformed output. A provider credential error is never reported as a failed EvidenceDesk login (`401`).
- Usage (token counts only) is stored with each answer and analysis. Prompts and document text are never logged.
- Only passages the signed-in user is authorized to read are sent to the provider. Sending them still transmits that text to Anthropic; see the security notice below.

## Local Embeddings (Optional)

Without embeddings, search is lexical BM25 only, and the UI says so. Hybrid is reported only when at least one searchable document has stored vectors for the configured model.

Two lightweight models are supported. Both use the BERT WordPiece vocabulary that EvidenceDesk's tokenizer implements and produce 384-dimension vectors; the download script pins an exact revision and verifies a SHA-256 checksum.

| Model | Licence | Disk | Pooling | Max tokens |
|---|---|---|---|---|
| `bge-small-en-v1.5` (recommended) | MIT | about 130 MB | CLS | 512 |
| `all-MiniLM-L6-v2` (lighter) | Apache-2.0 | about 90 MB | mean | 256 |

Both run on CPU through `onnxruntime`; no GPU is required. Multilingual models are not offered because they use a SentencePiece tokenizer or an extra projection layer that this provider does not implement.

```powershell
.\scripts\download_embedding_model.ps1 -Model bge-small-en-v1.5
# then, in .env:
#   EMBEDDING_PROVIDER=onnx_local
#   ONNX_EMBEDDING_MODEL_DIR=models/bge-small-en-v1.5
#   EMBEDDING_MODEL=bge-small-en-v1.5
cd backend
..\venv\Scripts\python.exe -m app.cli embed-missing   # embeds documents processed before embeddings were enabled
```

New uploads are embedded during processing. Vectors are stored with the model identity (checksum, pooling, length), so changing the model never mixes vectors; run `embed-missing --force` to re-embed. Back up `data/evidencedesk.db` before running it on an existing database.

## Evaluating Answer Quality

The automated tests use **mock transports and a scripted stub model**. They prove request formatting, parsing, error mapping, verification and scoring; they say nothing about how Claude performs. Real quality is measured only by the live evaluation, which uses the five synthetic PDFs in `sample_documents/` and the questions in `sample_documents/gold_question_set.json` in a temporary database (your database and uploads are never touched).

```powershell
cd backend
..\venv\Scripts\python.exe -m evaluation.run_live_eval --retrieval-only                # free: no model calls
..\venv\Scripts\python.exe -m evaluation.run_live_eval --retrieval-only --distractors  # free: adds 32 synthetic distractor documents
..\venv\Scripts\python.exe -m evaluation.run_live_eval --plan                          # free: request count and token estimate
..\venv\Scripts\python.exe -m evaluation.run_live_eval --confirm-paid-requests         # PAID: 15 questions + 7 scenarios = 22 requests
```

Only `--confirm-paid-requests` sends anything to the provider (synthetic passages and prompts, plus up to 2 retries per request for transient failures); without it the command refuses to run. If `EVIDENCEDESK_BLOCK_PAID_REQUESTS=1` is set, it refuses even with the flag, and every model or embedding HTTP client in the application fails before opening a connection (local ONNX embeddings are unaffected). The test suite sets that variable and `EVIDENCEDESK_ENV_FILE=none` for itself and every subprocess, so no test can load the project `.env` or reach a real provider.

Selecting what to run (combine with `--plan` first to see the cost):

| Option | Effect |
|---|---|
| `--question-set gold\|controls\|all` | The original 15 questions (default), the 2 control questions in `evaluation/control_questions.json` (a cross-document calculation over a proposal that was not approved, and a value the document records as missing), or both |
| `--questions Q15,C01` | Only these question IDs from the chosen set |
| `--scenarios priority` | Only the targeted scenarios: proposed vs approved, contractual exception, explicit supersession (`none` skips scenarios; IDs may be listed) |
| `--only-failed REPORT_DIR` | Rerun only questions and scenarios that failed an automatic check or errored in an earlier report |

Recommended targeted run once authorized (6 requests; the planner estimates about 46k input tokens at the configured maximum, usually less):

```powershell
..\venv\Scripts\python.exe -m evaluation.run_live_eval --plan --question-set all --questions Q15,C01,C02 --scenarios priority
```

The report in `evaluation_results/<UTC time>/` (gitignored) measures separately: retrieval (MRR, nDCG, precision, page and source coverage, and context size for fixed versus adaptive selection), quote validity versus claim support, answer kinds (answered, appropriate refusal, documented missing value, false refusal), unsupported claims, and seven cross-document scenarios scored as *detected*, *recognised as non-risk*, *appropriately absent*, *flagged below the over-flag threshold*, *over-flagged* or *missed*. The factual check is a phrase check; every answer is flagged for manual review. The token planner counts the actual prompts, schemas and questions with a local tokenizer; provider tokenization differs, so treat its figures as approximate.

## Run the Backend

```powershell
cd backend
..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Without `EVIDENCEDESK_DATABASE_URL` this uses `<project>/data/evidencedesk.db` from any working directory. To use another database, set the variable to an absolute SQLite URL first. If a variable is set in the shell and also in `.env`, the shell value wins and the backend logs a warning naming it (never its value); `Remove-Item Env:NAME` clears it.

Interactive OpenAPI docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Run the Frontend

The frontend reads the backend URL from `NEXT_PUBLIC_EVIDENCEDESK_API_URL` (default `http://127.0.0.1:8000`; see `frontend/.env.example`). The value is embedded at build time.

```powershell
cd frontend
npm install
npm run dev        # http://127.0.0.1:3000
npm run typecheck
npm run build
npm run start      # serves the production build on http://127.0.0.1:3000
```

Tailwind CSS and `@tailwindcss/postcss` are pinned to 4.3.3: later 4.3.x releases depend on an ESM-only `magic-string` that Node 22.11 cannot `require()` during `next build`.

## Run Tests

```powershell
cd backend
..\venv\Scripts\python.exe -m pytest -p no:cacheprovider -q
```

Tests use temporary databases and synthetic documents only. Model behaviour in tests comes from mock transports and scripted stubs, never a real provider. `tests/test_frontend_contract.py` checks that every endpoint called by `frontend/src/lib/api.ts` exists in the backend OpenAPI schema and that the TypeScript response types match the Pydantic models; `tests/test_security_audit.py` checks that every route requires authentication (except login, logout and health) and that admin routes require the admin role. Frontend: `npm run typecheck` and `npm run build`.

## Synthetic Demonstration

Everything below uses the fictional documents in `sample_documents/`. To keep your working database untouched, point the backend at a fresh one (`EVIDENCEDESK_DATABASE_URL` and `EVIDENCEDESK_UPLOAD_DIR` set to an empty folder, then `alembic upgrade head` and `create-user`).

1. **Documents.** Upload the five PDFs and process them. Open `02_employee_travel_policy.pdf`: the hotel-limit table appears once as page text and again as a *table* block pairing each city tier with its nightly limit.
2. **Investigation.** Select `02_employee_travel_policy.pdf` and `03_finance_meeting_minutes.pdf` and choose **Investigate selected**.
3. **Question.** Ask *"What is the approved Tier 1 hotel nightly limit, and was the proposed increase adopted?"* A good answer states INR 6,500 as approved and INR 7,200 as a deferred proposal. Open **Claim checks** to see each claim's type and check result, and click a citation to see the verified quote above its passage. If the model declares the INR 700 difference as a calculation, it shows as recomputed.
4. **Refusal.** Ask *"Which hotel chain is preferred?"* The documents do not say, so the expected answer is *insufficient evidence*, with no citations.
5. **Analysis.** Run **Analyse documents**. The proposal is not an operative rule, so the expected result is no confirmed contradiction: either no finding, or a non-risk finding (informational or resolved difference, `info` severity, calm styling) whose **How this was classified** panel shows the relationship assessment and the qualifying quote ("No policy change was approved.").
6. **Report.** Open **Report** for the classification counts (non-risk rows are marked "not a risk"), then print or download Markdown.

What a real model returns varies between runs; steps 3 and 5 describe the expected outcome, not a guaranteed one.

## Local MVP Versus Production

This repository is a **local, single-node MVP**. It is suitable for evaluation on synthetic or approved non-confidential documents on a trusted machine.

| Area | This MVP | Needed before production use |
|---|---|---|
| Hosting | Uvicorn and Next.js on `127.0.0.1`, plain HTTP | TLS, reverse proxy, process supervision, health monitoring |
| Database | SQLite (WAL) file, single writer | Managed database with backups, point-in-time recovery and migration rehearsal |
| Uploads | Local folder | Encrypted object storage with retention rules and malware scanning |
| Identity | Local accounts, scrypt hashes, bearer sessions, login throttling | Organizational SSO/MFA, central session revocation, audit export |
| Secrets | `.env` file at the project root | Secret manager; key rotation |
| Model provider | Direct calls with the operator's API key | Data-processing agreement, approved regions, spend limits, usage monitoring |
| Cancellation | **Stop waiting** stops the browser from waiting; a request that already reached the model may still finish and be billed | Server-side job queue with real cancellation |
| Extraction | Text layers only; no OCR; ruled PDF tables only | OCR pipeline with confidence scores if scanned documents are in scope |
| Verification | Deterministic provenance checks; meaning is not verified | Unchanged: findings remain indicators for human review |
| Evaluation | 15 gold questions, 2 controls, 7 scenarios, all synthetic | Domain-specific gold sets reviewed by subject-matter experts |

Known limitations: hybrid retrieval only helps when embeddings are configured, and on the synthetic distractor benchmark it scored below lexical retrieval; equal fused scores are ordered arbitrarily, so hybrid rankings can differ between runs. Live-model accuracy is measured only by an authorized live evaluation; the automated tests do not measure it.

> **Security notice:** EvidenceDesk is intended for local or internal deployment. Do not send confidential organizational documents to external model providers without explicit approval; a remote `LLM_BASE_URL` transmits retrieved passages to that provider.
