"""In-memory PDF text extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass

import fitz


class PdfExtractionError(Exception):
    """Base error for PDF extraction failures."""


class InvalidPdfError(PdfExtractionError):
    """Raised when the provided bytes are not a usable PDF."""


class PasswordProtectedPdfError(PdfExtractionError):
    """Raised when a PDF requires a password to open."""


@dataclass(frozen=True, slots=True)
class PageExtraction:
    """Extracted text for a single PDF page."""

    page_number: int
    text: str
    has_text: bool


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Full extraction result for a PDF document."""

    total_pages: int
    pages: list[PageExtraction]


def extract_text_from_pdf(pdf_bytes: bytes) -> ExtractionResult:
    """Extract plain text from each page of a PDF provided as bytes.

    Pages are numbered starting at 1. Pages with no extractable text are
    preserved with empty strings and ``has_text=False``.
    """
    if not pdf_bytes:
        raise InvalidPdfError("The uploaded file is empty.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises varied errors
        raise InvalidPdfError("The uploaded file is not a valid PDF.") from exc

    try:
        if document.needs_pass:
            raise PasswordProtectedPdfError(
                "Password-protected PDFs are not supported."
            )

        if document.page_count < 1:
            raise InvalidPdfError("The uploaded PDF contains no pages.")

        pages: list[PageExtraction] = []
        for index in range(document.page_count):
            page = document.load_page(index)
            text = page.get_text("text")
            pages.append(
                PageExtraction(
                    page_number=index + 1,
                    text=text,
                    has_text=bool(text.strip()),
                )
            )

        return ExtractionResult(total_pages=document.page_count, pages=pages)
    finally:
        document.close()
