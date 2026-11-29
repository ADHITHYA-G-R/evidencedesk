"""In-memory PDF text extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

# Table detection costs roughly a third of a second per page, so very long PDFs are read as
# page text only (all pages or none, so the output never depends on where a table falls).
MAX_TABLE_DETECTION_PAGES = 200
MAX_TABLES_PER_PAGE = 20
MERGED_CELL_MARKER = "[merged cell]"


class PdfExtractionError(Exception):
    """Base error for PDF extraction failures."""


class InvalidPdfError(PdfExtractionError):
    """Raised when the provided bytes are not a usable PDF."""


class PasswordProtectedPdfError(PdfExtractionError):
    """Raised when a PDF requires a password to open."""


@dataclass(frozen=True, slots=True)
class PdfTable:
    """A table found on a page: rows of cell text, header row first.

    Structure comes from PyMuPDF's table finder, accepted only for ruled tables (drawn lines or
    boxes); every cell's text is read again with the ordinary page-text extraction clipped to that
    cell, and the table is kept only if each cell text also occurs in the page text. No
    coordinates or offsets are exposed.
    """

    rows: tuple[tuple[str | None, ...], ...]


@dataclass(frozen=True, slots=True)
class PageExtraction:
    """Extracted text for a single PDF page."""

    page_number: int
    text: str
    has_text: bool
    tables: tuple[PdfTable, ...] = ()


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Full extraction result for a PDF document."""

    total_pages: int
    pages: list[PageExtraction]
    tables_detected: bool = False


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _ruled(table: object, drawings: list[dict]) -> bool:
    """At least one drawn line or box per row boundary touches the table.

    PyMuPDF's finder also proposes "tables" for plain text laid out in columns, where reading the
    first line as a header would invent column associations; such layouts stay page text only.
    """
    box = pymupdf.Rect(table.bbox)  # type: ignore[attr-defined]
    # A ruling line has a zero-height (or zero-width) rectangle, which never "intersects";
    # padding by one point makes it count.
    touching = sum(
        1 for item in drawings if (pymupdf.Rect(item["rect"]) + (-1, -1, 1, 1)).intersects(box)
    )
    return touching >= max(2, len(table.rows) - 1)  # type: ignore[attr-defined]


def _page_tables(page: pymupdf.Page, page_text: str) -> tuple[PdfTable, ...]:
    try:
        found = page.find_tables()
        drawings = page.get_drawings() if found.tables else []
    except Exception:  # noqa: BLE001 - a detector failure must not fail text extraction
        return ()
    normalized_page = _normalize(page_text)
    tables: list[PdfTable] = []
    for table in found.tables[:MAX_TABLES_PER_PAGE]:
        if not _ruled(table, drawings):
            continue
        rows: list[tuple[str | None, ...]] = []
        for row in table.rows:
            values: list[str | None] = []
            for cell in row.cells:
                if cell is None:
                    values.append(MERGED_CELL_MARKER)
                    continue
                text = page.get_text("text", clip=cell).strip()
                values.append(text or None)
            rows.append(tuple(values))
        if len(rows) < 2 or max(len(row) for row in rows) < 2:
            continue
        cells = [value for row in rows for value in row if value and value != MERGED_CELL_MARKER]
        if not cells or any(_normalize(value) not in normalized_page for value in cells):
            continue
        tables.append(PdfTable(rows=tuple(rows)))
    return tuple(tables)


def extract_text_from_pdf(pdf_bytes: bytes, *, detect_tables: bool = False) -> ExtractionResult:
    """Extract plain text from each page of a PDF provided as bytes.

    Pages are numbered starting at 1. Pages with no extractable text are
    preserved with empty strings and ``has_text=False``. With ``detect_tables``,
    pages also carry validated tables (see ``PdfTable``), unless the PDF has
    more than ``MAX_TABLE_DETECTION_PAGES`` pages.
    """
    if not pdf_bytes:
        raise InvalidPdfError("The uploaded file is empty.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises varied errors
        raise InvalidPdfError("The uploaded file is not a valid PDF.") from exc

    try:
        if document.needs_pass:
            raise PasswordProtectedPdfError(
                "Password-protected PDFs are not supported."
            )

        if document.page_count < 1:
            raise InvalidPdfError("The uploaded PDF contains no pages.")

        with_tables = detect_tables and document.page_count <= MAX_TABLE_DETECTION_PAGES
        pages: list[PageExtraction] = []
        for index in range(document.page_count):
            page = document.load_page(index)
            text = page.get_text("text")
            pages.append(
                PageExtraction(
                    page_number=index + 1,
                    text=text,
                    has_text=bool(text.strip()),
                    tables=_page_tables(page, text) if with_tables and text.strip() else (),
                )
            )

        return ExtractionResult(total_pages=document.page_count, pages=pages, tables_detected=with_tables)
    finally:
        document.close()
