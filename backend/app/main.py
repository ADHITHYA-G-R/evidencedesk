"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.investigations import router as investigations_router
from app.api.qa import router as qa_router
from app.api.system import router as system_router
from app.core.config import settings
from app.db.init_db import initialize_database


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Verify the database schema before serving requests.

    Startup only checks (read-only) that the schema already matches this
    release and fails fast with instructions if it does not. It never creates
    tables or runs migrations; apply those explicitly with Alembic.
    """
    initialize_database()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
)

if settings.cors_allow_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_allow_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
        expose_headers=["Content-Disposition"],
    )

app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(qa_router)
app.include_router(investigations_router)
app.include_router(system_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return a simple status payload confirming the API is running."""
    return {"status": "ok"}
