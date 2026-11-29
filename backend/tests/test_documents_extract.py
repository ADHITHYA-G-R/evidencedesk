"""Tests for POST /documents/extract."""

from __future__ import annotations

import anyio
import pymupdf
from httpx import ASGITransport, AsyncClient, Response

from app.core.config import settings
from app.main import app


def _make_pdf(page_texts: list[str | None]) -> bytes:
    """Build an in-memory PDF.

    ``None`` creates a blank page with no extractable text. A string inserts
    that text onto the page.
    """
    document = pymupdf.open()
    try:
        for text in page_texts:
            page = document.new_page()
            if text is not None:
                page.insert_text((72, 72), text)
        return document.tobytes()
    finally:
        document.close()


def _make_password_protected_pdf() -> bytes:
    """Build an encrypted PDF that requires a password."""
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), "Confidential content")
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw="secret",
            owner_pw="owner",
        )
    finally:
        document.close()


def _post_extract(
    filename: str | None,
    content: bytes,
    content_type: str = "application/pdf",
) -> Response:
    """POST multipart form data to the extract endpoint."""

    async def _request() -> Response:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            files = {
                "file": (
                    filename,
                    content,
                    content_type,
                )
            }
            return await client.post("/documents/extract", files=files)

    return anyio.run(_request)


def test_extract_single_page_pdf() -> None:
    pdf_bytes = _make_pdf(["Hello EvidenceDesk"])

    response = _post_extract("single.pdf", pdf_bytes)

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "single.pdf"
    assert payload["total_pages"] == 1
    assert len(payload["pages"]) == 1
    assert payload["pages"][0]["page_number"] == 1
    assert "Hello EvidenceDesk" in payload["pages"][0]["text"]
    assert payload["pages"][0]["has_text"] is True


def test_extract_multi_page_pdf_numbering_and_count() -> None:
    pdf_bytes = _make_pdf(["Page one content", "Page two content", "Page three content"])

    response = _post_extract("multi.pdf", pdf_bytes)

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_pages"] == 3
    assert [page["page_number"] for page in payload["pages"]] == [1, 2, 3]
    assert "Page one content" in payload["pages"][0]["text"]
    assert "Page two content" in payload["pages"][1]["text"]
    assert "Page three content" in payload["pages"][2]["text"]
    assert all(page["has_text"] is True for page in payload["pages"])


def test_extract_page_with_no_text() -> None:
    pdf_bytes = _make_pdf(["Visible text", None])

    response = _post_extract("mixed.pdf", pdf_bytes)

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_pages"] == 2
    assert payload["pages"][0]["has_text"] is True
    assert "Visible text" in payload["pages"][0]["text"]
    assert payload["pages"][1]["page_number"] == 2
    assert payload["pages"][1]["text"] == ""
    assert payload["pages"][1]["has_text"] is False


def test_reject_invalid_pdf_content() -> None:
    response = _post_extract("fake.pdf", b"this is not a pdf")

    assert response.status_code == 400
    assert "valid PDF" in response.json()["detail"]


def test_reject_incorrect_file_extension() -> None:
    pdf_bytes = _make_pdf(["Valid PDF body"])

    response = _post_extract("notes.txt", pdf_bytes, content_type="text/plain")

    assert response.status_code == 400
    assert ".pdf" in response.json()["detail"]


def test_reject_empty_upload() -> None:
    response = _post_extract("empty.pdf", b"")

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_reject_upload_exceeding_size_limit() -> None:
    oversized = b"%PDF-1.4\n" + (b"x" * settings.max_upload_bytes)

    response = _post_extract("huge.pdf", oversized)

    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"]


def test_reject_password_protected_pdf() -> None:
    pdf_bytes = _make_password_protected_pdf()

    response = _post_extract("locked.pdf", pdf_bytes)

    assert response.status_code == 400
    assert "Password-protected" in response.json()["detail"]
