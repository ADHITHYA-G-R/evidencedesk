"""FastAPI application entry point."""

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.core.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
)

app.include_router(documents_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return a simple status payload confirming the API is running."""
    return {"status": "ok"}
