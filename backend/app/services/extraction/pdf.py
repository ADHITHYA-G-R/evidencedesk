"""Native PDF extractor: an adapter over ``app.services.pdf_extraction``.

All parsing is done by the existing ``extract_text_from_pdf`` (PyMuPDF
``get_text("text")`` per page). This module only maps its result into the
normalized representation, one block per page:

* block ``index`` is the 0-based position, ``page_number`` the original 1-based
  page number, both in page order;
* ``text`` is the page text exactly as ``extract_text_from_pdf`` returned it;
* pages without extractable text stay in the result with ``text == ""``;
* no section information is produced (the native strategy reads no outline).

No OCR, table extraction or alternative parser is involved.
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
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)

PDF_MIME_TYPE = "application/pdf"

# Version of the strategy "PyMuPDF plain text per page, one block per page" as
# implemented here. Increase it whenever the normalized output for the same PDF
# bytes could change (different text mode, page mapping, added sections, ...).
PDF_NATIVE_TEXT_STRATEGY_VERSION = "1"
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
        as an ``InvalidPdfError`` (its ``fitz.open`` handler catches every
        exception), so it is never classified as a malformed document.
        """
        if not isinstance(data, bytes):
            raise TypeError(f"PDF data must be bytes, got {type(data).__name__}.")

        try:
            result = extract_text_from_pdf(data)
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

        blocks = tuple(
            ExtractedBlock(
                index=position,
                text=page.text,
                locator=PdfPageLocator(page_number=page.page_number),
                content_type=BlockContentType.TEXT,
            )
            for position, page in enumerate(result.pages)
        )
        return NormalizedDocument(
            document_format=DocumentFormat.PDF,
            mime_type=PDF_MIME_TYPE,
            extractor=self._identity,
            blocks=blocks,
        )
