# EvidenceDesk

An evidence-grounded document intelligence and investigation platform powered by Retrieval-Augmented Generation (RAG).

EvidenceDesk lets investigators upload PDF, Word (DOCX), Excel (XLSX), CSV and plain-text documents, process them into provenance-verified blocks and passages, search them with lexical BM25 (SQLite FTS5) and optional semantic vector retrieval, ask natural-language questions backed by exact source citations, and run bounded "Analyse documents" reviews that produce verified, cited findings for human review.

## Architecture

```text
backend/
    alembic/                     # Schema migrations (head: 0005_auth_investigations)
    app/
        main.py                  # FastAPI app, lifespan schema check, localhost CORS
        cli.py                   # `python -m app.cli create-user` account bootstrap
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
            retrieval/           # Access-scoped FTS5 BM25, SQLite cosine, RRF hybrid
            access.py, auth.py   # Deny-by-default document access, password hashing, sessions
            qa.py                # Grounded QA + citation/quote/claim verification
            investigations.py    # Snapshots, bounded analysis, finding verification, reports
    tests/                       # Regression, migration, access, investigation and contract tests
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
| PDF | Text layer only; scanned pages are not OCR'd |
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

## Setup & Database Migration (PowerShell)

Back up the database, then run Alembic explicitly with `EVIDENCEDESK_DATABASE_URL` set:

```powershell
cd backend
Copy-Item ..\data\evidencedesk.db ("..\data\evidencedesk.backup-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".db")
$env:EVIDENCEDESK_DATABASE_URL = "sqlite:///../data/evidencedesk.db"
..\venv\Scripts\python.exe -m alembic upgrade head
```

The server refuses to start against a database that is not at the head revision. Restart any running backend after migrating.

Create the first administrator (prompts for the password; minimum 10 characters):

```powershell
..\venv\Scripts\python.exe -m app.cli create-user --username admin --role admin --display-name "Administrator"
```

Analysts can then be created from **Settings & status** in the web app, or with `--role analyst --department "Finance"`.

## Configuration (`.env` at Project Root)

Process environment variables take precedence over `.env`, which takes precedence over built-in defaults. **Do not commit secrets.**

| Variable | Default | Notes |
|---|---|---|
| `EVIDENCEDESK_DATABASE_URL` | *(required for Alembic)* | SQLite database URL (`sqlite:///../data/evidencedesk.db`) |
| `EVIDENCEDESK_UPLOAD_DIR` | `<project>/data/uploads` | Directory for stored uploads |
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
| `AUTH_SESSION_HOURS` | `12` | Bearer session lifetime |
| `AUTH_MAX_FAILED_LOGINS` | `5` | Failed attempts before a temporary lockout |
| `AUTH_LOCKOUT_SECONDS` | `300` | Lockout duration |
| `INVESTIGATION_MAX_QUERIES` | `8` | Search probes per analysis run |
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
..\venv\Scripts\python.exe -m evaluation.run_live_eval --retrieval-only   # free: no model calls
..\venv\Scripts\python.exe -m evaluation.run_live_eval --plan             # prints the planned request count and token upper bounds
..\venv\Scripts\python.exe -m evaluation.run_live_eval --confirm-paid-requests
```

Only the last command sends anything to the provider (the synthetic passages and prompts, up to 19 requests, plus retries for transient failures). Without `--confirm-paid-requests` it refuses to run. The report in `evaluation_results/<UTC time>/` (gitignored) measures separately: retrieval success, automated factual checks, citation validity, unsupported claims, appropriate refusal, false refusals, and four cross-document scenarios (contradictory policies, proposed versus approved, contractual exceptions, missing authorization). The automated factual check is a phrase check; every answer is flagged for manual review.

## Run the Backend

```powershell
cd backend
$env:EVIDENCEDESK_DATABASE_URL = "sqlite:///../data/evidencedesk.db"
..\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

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

Tests use temporary databases and synthetic documents only. `tests/test_frontend_contract.py` checks that every endpoint called by `frontend/src/lib/api.ts` exists in the backend OpenAPI schema and that the TypeScript response types match the Pydantic models.

> **Security notice:** EvidenceDesk is intended for local or internal deployment. Do not send confidential organizational documents to external model providers without explicit approval; a remote `LLM_BASE_URL` transmits retrieved passages to that provider.
