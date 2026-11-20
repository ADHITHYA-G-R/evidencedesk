"""Health-check endpoint tests."""

import anyio
from httpx import ASGITransport, AsyncClient

from app.main import app


def test_health_check() -> None:
    """GET /health should report that the application is running."""

    async def _request() -> None:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    anyio.run(_request)
