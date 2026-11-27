"""Translate LLM provider failures into HTTP responses."""

from __future__ import annotations

import math

from fastapi import HTTPException

from app.services.llm import LLMError


def llm_http_exception(exc: LLMError) -> HTTPException:
    """Status and message come from the error class; ``Retry-After`` is set for throttling."""
    headers: dict[str, str] | None = None
    retry_after = exc.retry_after_seconds
    if retry_after is not None and retry_after >= 0:
        headers = {"Retry-After": str(max(1, math.ceil(retry_after)))}
    return HTTPException(status_code=exc.http_status, detail=str(exc), headers=headers)
