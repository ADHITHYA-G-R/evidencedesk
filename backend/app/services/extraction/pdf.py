"""Native PDF extractor: an adapter over ``app.services.pdf_extraction``.

All parsing is done by the existing ``extract_text_from_pdf`` (PyMuPDF
``get_text("text")`` per page). This module maps its result into the
normalized representation:

* every page has one ``TEXT`` block holding the page text exactly as
  ``extract_text_from_pdf`` returned it (``""`` when the page has none), in
  page order; ``page_number`` is the original 1-based page number;
* after a page's text block come ``TABLE`` blocks for the tables validated on
  that page (version 2): a header-paired rendering (``tabular``) of cell text
  that also occurs verbatim in the page text, so a row keeps "column: value"
  associations and units in headers. The locator is the page; no table
  coordinates or source offsets are exposed;
* no section information is produced (the native strategy reads no outline).

Limitations: only ruled tables (drawn lines or boxes) become table blocks;
text laid out in columns without rules stays page text only; merged cells
render as ``[merged cell]``; scanned pages have no text and therefore no
tables (no OCR is performed); PDFs over 200 pages are read as page text only.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from typing import ClassVar

from app.services.extraction.errors import (
    DocumentExtractionError,
    InvalidDocumentError,
    PasswordProtectedDocumentError,
)
from app.services.extraction.locators import SourceLocator, require_int
from app.services.extraction.model import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
)
from app.services.extraction.tabular import (
    TableRow,
    build_header_labels,
    check_cell_length,
    check_table_limits,
    render_table_block,
    split_header_and_data,
)
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)

PDF_MIME_TYPE = "application/pdf"

# Version of the strategy "PyMuPDF plain text per page, one block per page" as
# implemented here. Increase it whenever the normalized output for the same PDF
# bytes could change (different text mode, page mapping, added sections, ...).
PDF_NATIVE_TEXT_STRATEGY_VERSION = "2"
PDF_NATIVE_TEXT_EXTRACTOR_NAME = "pdf-native-text"


@dataclass(frozen=True)
class PdfPageLocator(SourceLocator):
    """One page of a PDF.

    ``page_number`` is **1-based**: the first page is 1, as shown by PDF viewers
    and as already exposed by the API. It is the physical page position, not a
    printed page label.
    """

    kind: ClassVar[str] = "pdf.page"
    unit: ClassVar[str] = "page"

    page_number: int

    def __post_init__(self) -> None:
        require_int(self.page_number, "PdfPageLocator.page_number", minimum=1)

    def describe(self) -> str:
        return f"page {self.page_number}"


def _render_pdf_table(
    rows: tuple[tuple[str | None, ...], ...], *, table_number: int, page_number: int
) -> str | None:
    """Header-paired rendering of a validated table; ``None`` when it exceeds the table limits."""
    columns = max(len(row) for row in rows)
    try:
        check_table_limits(
            rows=len(rows), columns=columns, cells=sum(len(row) for row in rows), label="PDF table"
        )
        for row in rows:
            for value in row:
                if value:
                    check_cell_length(value, label="PDF table")
    except InvalidDocumentError:
        return None
    header, data = split_header_and_data(
        [TableRow(row_number=number, values=row) for number, row in enumerate(rows, start=1)]
    )
    if header is None or not data:
        return None
    return render_table_block(
        headers=build_header_labels(header, columns, str),
        column_ref=str,
        rows=data,
        context_line=f"Table {table_number} (page {page_number}; cell text as printed on the page)",
    )


@lru_cache(maxsize=1)
def _pymupdf_version() -> str | None:
    """Version of the installed PyMuPDF distribution, if it can be determined."""
    try:
        return metadata.version("PyMuPDF")
    except metadata.PackageNotFoundError:
        return None


class PdfDocumentExtractor:
    """``DocumentExtractor`` for PDF files, delegating to ``extract_text_from_pdf``."""

    def __init__(self) -> None:
        engine_version = _pymupdf_version()
        self._identity = ExtractorIdentity(
            name=PDF_NATIVE_TEXT_EXTRACTOR_NAME,
            version=PDF_NATIVE_TEXT_STRATEGY_VERSION,
            engine="PyMuPDF" if engine_version is not None else None,
            engine_version=engine_version,
        )

    @property
    def identity(self) -> ExtractorIdentity:
        return self._identity

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]:
        return frozenset({DocumentFormat.PDF})

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]:
        return frozenset({PdfPageLocator})

    def extract(self, data: bytes) -> NormalizedDocument:
        """Extract ``data`` as a PDF.

        Failures keep the behaviour of ``extract_text_from_pdf`` with the same
        messages, re-raised as the format-independent error types:
        ``InvalidPdfError`` becomes ``InvalidDocumentError`` (this includes empty
        input and PDFs without pages), ``PasswordProtectedPdfError`` becomes
        ``PasswordProtectedDocumentError``, and any other parser failure becomes
        ``DocumentExtractionError``. The original exception is the ``__cause__``.

        Resource exhaustion is not a document problem: a ``MemoryError`` is
        re-raised unchanged, including when ``extract_text_from_pdf`` reports it
        as an ``InvalidPdfError`` (its ``pymupdf.open`` handler catches every
        exception), so it is never classified as a malformed document.
        """
        if not isinstance(data, bytes):
            raise TypeError(f"PDF data must be bytes, got {type(data).__name__}.")

        try:
            result = extract_text_from_pdf(data, detect_tables=True)
        except PasswordProtectedPdfError as exc:
            raise PasswordProtectedDocumentError(str(exc)) from exc
        except InvalidPdfError as exc:
            if isinstance(exc.__cause__, MemoryError):
                raise exc.__cause__
            raise InvalidDocumentError(str(exc)) from exc
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - PyMuPDF raises varied errors
            raise DocumentExtractionError("Unable to extract text from the PDF.") from exc

        blocks: list[ExtractedBlock] = []
        table_number = 0
        for page in result.pages:
            locator = PdfPageLocator(page_number=page.page_number)
            blocks.append(
                ExtractedBlock(index=len(blocks), text=page.text, locator=locator, content_type=BlockContentType.TEXT)
            )
            for table in page.tables:
                table_number += 1
                rendered = _render_pdf_table(table.rows, table_number=table_number, page_number=page.page_number)
                if rendered is not None:
                    blocks.append(
                        ExtractedBlock(
                            index=len(blocks), text=rendered, locator=locator, content_type=BlockContentType.TABLE
                        )
                    )
        return NormalizedDocument(
            document_format=DocumentFormat.PDF,
            mime_type=PDF_MIME_TYPE,
            extractor=self._identity,
            blocks=blocks,
        )
