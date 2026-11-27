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
- **Model Providers (optional):** OpenAI-compatible HTTP endpoints via `httpx`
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
| `EMBEDDING_PROVIDER` | `none` | `none`, `openai_compatible`, or `onnx_local` |
| `EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible `/embeddings` base URL |
| `EVIDENCEDESK_EMBEDDING_API_KEY` | `None` | API key for remote embedding endpoints (`SecretStr`) |
| `EMBEDDING_MODEL` | `None` | Embedding model identifier |
| `EMBEDDING_MODEL_VERSION` | `1` | Version tag isolating persisted vectors |
| `EMBEDDING_DIMENSIONS` | `None` | Optional fixed expected embedding dimension |
| `ONNX_EMBEDDING_MODEL_DIR` | `None` | Local folder containing `model.onnx` + `vocab.txt` when `onnx_local` |
| `LLM_PROVIDER` | `none` | `none` or `openai_compatible` |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI-compatible `/chat/completions` base URL |
| `EVIDENCEDESK_LLM_API_KEY` | `None` | API key for remote LLM endpoints (`SecretStr`) |
| `LLM_MODEL` | `None` | Chat/completion model identifier |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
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
