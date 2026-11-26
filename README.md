# EvidenceDesk

An evidence-grounded document investigation and review platform powered by Retrieval-Augmented Generation (RAG).

EvidenceDesk helps users investigate document collections, retrieve relevant information, verify supporting evidence, identify potential inconsistencies, and generate structured review reports.

## Current Backend Architecture

The backend is a modular FastAPI application. At this stage it provides application configuration and a health-check endpoint only. RAG pipelines, database connectivity, and LLM/embedding integrations are intentionally deferred.

```text
backend/
    app/
        __init__.py
        main.py              # FastAPI application and /health endpoint
        core/
            __init__.py
            config.py        # Pydantic Settings (.env support)
    tests/
        test_health.py       # HTTPX-based health-check test
    pytest.ini
```

## Technology Stack

- **Backend:** Python, FastAPI, Uvicorn
- **PDF extraction (planned use):** PyMuPDF
- **Vector database (planned):** PostgreSQL with pgvector
- **Frontend (planned):** Next.js, TypeScript
- **LLM / embeddings:** To be integrated in later stages

## Prerequisites

- Python 3.11+ recommended
- The existing project virtual environment (`venv`)
- Dependencies listed in `requirements.txt` (already installed in `venv`)

## Setup

### Activate the virtual environment (PowerShell)

From the project root:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run this once for the current user, then retry activation:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Confirm dependencies

```powershell
python -m pip show fastapi uvicorn pydantic-settings httpx pytest
```

## Run the FastAPI application

From the project root, with the virtual environment activated:

```powershell
cd backend
uvicorn app.main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

- Health check: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Interactive docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Optional configuration can be provided via a single `.env` file at the **project root** (next to `requirements.txt`). Its location does not depend on the directory you launch Python or Uvicorn from, and no other directory is searched. Process environment variables take precedence over `.env`, which takes precedence over built-in defaults. Alembic ignores `.env` and requires `EVIDENCEDESK_DATABASE_URL` in the process environment. Supported settings include:

| Variable       | Default         | Description                |
|----------------|-----------------|----------------------------|
| `APP_NAME`     | `EvidenceDesk`  | Application title          |
| `APP_VERSION`  | `0.1.0`         | Application version        |
| `DEBUG`        | `false`         | Enable FastAPI debug mode  |

## Run tests

From the project root, with the virtual environment activated:

```powershell
cd backend
pytest
```

## Development Status

Initial backend foundation: FastAPI app, configuration via Pydantic Settings, health-check endpoint, and a basic pytest suite. RAG, database, and model integrations are not implemented yet.
