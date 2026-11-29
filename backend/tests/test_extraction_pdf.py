"""Native PDF extractor: normalization, regression against the existing extractor.

Documents are generated in memory or are the synthetic PDFs under
``sample_documents/``. No database, FastAPI request or storage is involved.
"""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pymupdf
import pytest

from app.services import pdf_extraction
from app.services.extraction import (
    BlockContentType,
    DocumentExtractionError,
    DocumentExtractor,
    DocumentFormat,
    InvalidDocumentError,
    NormalizedDocument,
    PasswordProtectedDocumentError,
    PdfDocumentExtractor,
    PdfPageLocator,
    create_default_registry,
)
from app.services.extraction import pdf as pdf_module
from app.services.pdf_extraction import (
    InvalidPdfError,
    PasswordProtectedPdfError,
    extract_text_from_pdf,
)

BACKEND_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DOCUMENTS = BACKEND_ROOT.parent / "sample_documents"
SAMPLE_PDFS = sorted(SAMPLE_DOCUMENTS.glob("*.pdf"))


def _make_pdf(page_texts: list[str | None]) -> bytes:
    document = pymupdf.open()
    try:
        for text_value in page_texts:
            page = document.new_page()
            if text_value is not None:
                page.insert_text((72, 72), text_value)
        return document.tobytes()
    finally:
        document.close()


def _make_password_protected_pdf() -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page()
        page.insert_text((72, 72), "Confidential content")
        return document.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner"
        )
    finally:
        document.close()


def _make_zero_page_pdf() -> bytes:
    """A structurally valid PDF whose page tree is empty.

    PyMuPDF refuses to save a document without pages, so the file is written by
    hand: a catalog, an empty ``/Pages`` node and a correct cross-reference table.
    PyMuPDF opens it with ``page_count == 0``.
    """
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [] /Count 0 >>"]
    body = b"%PDF-1.4\n"
    offsets = []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n".encode()
    xref_at = len(body)
    body += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    body += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    body += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return body


@pytest.fixture
def extractor() -> PdfDocumentExtractor:
    return PdfDocumentExtractor()


SYNTHETIC_PDFS = {
    "single page": [_make_pdf(["Only page"])],
    "multi page": [_make_pdf([f"Page {number} body text" for number in range(1, 13)])],
    "blank pages interleaved": [_make_pdf([None, "Text A", None, None, "Text B", None])],
    "unicode": [_make_pdf(["Caf\u00e9 r\u00e9sum\u00e9 \u00fc\u00f1\u00ee\u00e7\u00f8d\u00e9 \u00a9 \u2013 \u201cquotes\u201d"])],
    "multi line": [_make_pdf(["alpha\nbeta\n\ngamma"])],
}


def _regression_inputs() -> list[tuple[str, bytes]]:
    inputs = [(name, values[0]) for name, values in SYNTHETIC_PDFS.items()]
    inputs += [(path.name, path.read_bytes()) for path in SAMPLE_PDFS]
    return inputs


# --------------------------------------------------------------------------
# Regression: identical to the existing extraction implementation
# --------------------------------------------------------------------------


def test_synthetic_sample_documents_are_available() -> None:
    assert len(SAMPLE_PDFS) >= 5


@pytest.mark.parametrize(
    ("label", "data"), _regression_inputs(), ids=[name for name, _ in _regression_inputs()]
)
def test_adapter_matches_existing_extraction_page_for_page(
    label: str, data: bytes, extractor: PdfDocumentExtractor
) -> None:
    existing = extract_text_from_pdf(data)
    normalized = extractor.extract(data)

    # Page text blocks are unchanged; table blocks (version 2) are added after their page.
    text_blocks = [b for b in normalized.blocks if b.content_type is BlockContentType.TEXT]
    assert [b.index for b in normalized.blocks] == list(range(len(normalized.blocks)))
    assert len(text_blocks) == existing.total_pages == len(existing.pages)
    assert [b.locator.page_number for b in text_blocks] == [  # type: ignore[attr-defined]
        page.page_number for page in existing.pages
    ]
    for page, block in zip(existing.pages, text_blocks, strict=True):
        assert block.locator == PdfPageLocator(page_number=page.page_number)
        assert block.text == page.text  # byte-for-byte, no stripping or decoration
        assert block.has_text == page.has_text
        assert block.unit == "page"
        assert block.content_type is BlockContentType.TEXT
        assert block.section is None


def test_adapter_uses_the_existing_function_and_not_a_second_parser(
    monkeypatch: pytest.MonkeyPatch, extractor: PdfDocumentExtractor
) -> None:
    calls: list[bytes] = []
    original = pdf_module.extract_text_from_pdf

    def spy(data: bytes, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(data)
        return original(data, **kwargs)

    monkeypatch.setattr(pdf_module, "extract_text_from_pdf", spy)
    data = _make_pdf(["delegated"])

    extractor.extract(data)

    assert calls == [data]


def test_text_is_exactly_what_pymupdf_reports_for_each_page(
    extractor: PdfDocumentExtractor,
) -> None:
    data = _make_pdf(["First \u00e9", None, "Third\nline two"])
    document = pymupdf.open(stream=data, filetype="pdf")
    try:
        expected = [document.load_page(i).get_text("text") for i in range(document.page_count)]
    finally:
        document.close()

    assert [block.text for block in extractor.extract(data).blocks] == expected


def test_text_has_no_artificial_header_or_locator_prepended(
    extractor: PdfDocumentExtractor,
) -> None:
    result = extractor.extract(_make_pdf(["Clause 4 applies."]))

    assert result.blocks[0].text == "Clause 4 applies.\n"
    assert not result.blocks[0].text.lower().startswith("page")


# --------------------------------------------------------------------------
# Locators, numbering, ordering, empty pages
# --------------------------------------------------------------------------


def test_page_numbers_are_one_based_and_blocks_are_zero_based_in_document_order(
    extractor: PdfDocumentExtractor,
) -> None:
    result = extractor.extract(SYNTHETIC_PDFS["multi page"][0])

    assert [block.index for block in result.blocks] == list(range(12))
    assert [block.locator.page_number for block in result.blocks] == list(range(1, 13))  # type: ignore[attr-defined]
    assert [block.locator.describe() for block in result.blocks[:2]] == ["page 1", "page 2"]
    # Page order follows the PDF, not any sorting of the text.
    assert [block.text for block in result.blocks][:3] == [
        "Page 1 body text\n", "Page 2 body text\n", "Page 3 body text\n",
    ]


def test_empty_pdf_pages_are_preserved_as_empty_blocks(extractor: PdfDocumentExtractor) -> None:
    result = extractor.extract(_make_pdf([None, "Text A", None, None, "Text B", None]))

    assert len(result.blocks) == 6
    assert [block.locator.page_number for block in result.blocks] == [1, 2, 3, 4, 5, 6]  # type: ignore[attr-defined]
    assert [block.text == "" for block in result.blocks] == [True, False, True, True, False, True]
    assert [block.has_text for block in result.blocks] == [False, True, False, False, True, False]
    assert all(block.unit == "page" for block in result.blocks)


def test_a_document_of_only_empty_pages_still_has_one_block_per_page(
    extractor: PdfDocumentExtractor,
) -> None:
    result = extractor.extract(_make_pdf([None, None]))

    assert [(b.index, b.text, b.has_text) for b in result.blocks] == [
        (0, "", False),
        (1, "", False),
    ]


def test_extraction_is_deterministic(extractor: PdfDocumentExtractor) -> None:
    data = SYNTHETIC_PDFS["blank pages interleaved"][0]

    first, second = extractor.extract(data), PdfDocumentExtractor().extract(data)

    assert first == second
    assert first.to_dict() == second.to_dict()


# --------------------------------------------------------------------------
# Identity, format, interface conformance
# --------------------------------------------------------------------------


def test_result_metadata_and_extractor_identity(extractor: PdfDocumentExtractor) -> None:
    result = extractor.extract(_make_pdf(["x"]))

    assert isinstance(result, NormalizedDocument)
    assert result.document_format is DocumentFormat.PDF
    assert result.mime_type == "application/pdf"
    assert result.extractor == extractor.identity
    assert result.extractor.name == "pdf-native-text"
    assert result.extractor.version == pdf_module.PDF_NATIVE_TEXT_STRATEGY_VERSION == "2"
    assert result.extractor.engine == "PyMuPDF"
    # The engine version is read from the installed distribution, not hard-coded.
    assert result.extractor.engine_version == metadata.version("PyMuPDF")


def test_extractor_conforms_to_the_interface(extractor: PdfDocumentExtractor) -> None:
    assert isinstance(extractor, DocumentExtractor)
    assert extractor.supported_formats == frozenset({DocumentFormat.PDF})


def test_registry_extract_equals_direct_extraction() -> None:
    data = _make_pdf(["through registry", None])

    assert create_default_registry().extract("pdf", data) == PdfDocumentExtractor().extract(data)


# --------------------------------------------------------------------------
# Failure behaviour
# --------------------------------------------------------------------------


def _existing_failure(data: bytes) -> Exception:
    with pytest.raises(pdf_extraction.PdfExtractionError) as excinfo:
        extract_text_from_pdf(data)
    return excinfo.value


@pytest.mark.parametrize(
    "data",
    [b"", b"definitely not a pdf", b"%PDF-1.7\nbroken", b"\x00\x01\x02" * 50],
    ids=["empty", "plain-text", "truncated-header", "binary-noise"],
)
def test_invalid_input_raises_the_normalized_error_with_the_same_message(
    data: bytes, extractor: PdfDocumentExtractor
) -> None:
    original = _existing_failure(data)
    assert isinstance(original, InvalidPdfError)

    with pytest.raises(InvalidDocumentError) as excinfo:
        extractor.extract(data)

    assert str(excinfo.value) == str(original)
    assert isinstance(excinfo.value.__cause__, InvalidPdfError)


def test_a_valid_pdf_without_pages_raises_the_normalized_error_with_the_same_message(
    extractor: PdfDocumentExtractor,
) -> None:
    data = _make_zero_page_pdf()
    with pymupdf.open(stream=data, filetype="pdf") as document:  # the fixture really is a PDF
        assert document.page_count == 0
    original = _existing_failure(data)
    assert str(original) == "The uploaded PDF contains no pages."

    with pytest.raises(InvalidDocumentError) as excinfo:
        extractor.extract(data)

    assert str(excinfo.value) == "The uploaded PDF contains no pages."
    assert isinstance(excinfo.value.__cause__, InvalidPdfError)
    with pytest.raises(InvalidDocumentError, match="no pages"):
        create_default_registry().extract("pdf", data)


def test_password_protected_pdf_raises_the_normalized_error(
    extractor: PdfDocumentExtractor,
) -> None:
    data = _make_password_protected_pdf()
    original = _existing_failure(data)
    assert isinstance(original, PasswordProtectedPdfError)

    with pytest.raises(PasswordProtectedDocumentError) as excinfo:
        extractor.extract(data)

    assert str(excinfo.value) == str(original)
    assert isinstance(excinfo.value.__cause__, PasswordProtectedPdfError)
    assert "Confidential" not in str(excinfo.value)


def test_unexpected_parser_failure_becomes_a_generic_extraction_error_without_leaking_detail(
    monkeypatch: pytest.MonkeyPatch, extractor: PdfDocumentExtractor
) -> None:
    def explode(_data: bytes, **_kwargs):  # type: ignore[no-untyped-def]
        raise RuntimeError("secret page content: salary 100000")

    monkeypatch.setattr(pdf_module, "extract_text_from_pdf", explode)

    with pytest.raises(DocumentExtractionError) as excinfo:
        extractor.extract(b"%PDF anything")

    assert type(excinfo.value) is DocumentExtractionError
    assert "secret" not in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_memory_error_is_never_reported_as_a_document_problem(
    monkeypatch: pytest.MonkeyPatch, extractor: PdfDocumentExtractor
) -> None:
    failure = MemoryError()

    def exhausted(_data: bytes, **_kwargs):  # type: ignore[no-untyped-def]
        raise failure

    monkeypatch.setattr(pdf_module, "extract_text_from_pdf", exhausted)

    with pytest.raises(MemoryError) as excinfo:
        extractor.extract(b"%PDF anything")
    assert excinfo.value is failure
    with pytest.raises(MemoryError):
        create_default_registry().extract("pdf", b"%PDF anything")


def test_memory_error_while_opening_is_not_mistaken_for_an_invalid_pdf(
    monkeypatch: pytest.MonkeyPatch, extractor: PdfDocumentExtractor
) -> None:
    """``extract_text_from_pdf`` turns *any* ``pymupdf.open`` failure into ``InvalidPdfError``.

    The adapter must look at the cause so that resource exhaustion keeps its type.
    """
    failure = MemoryError()

    def exhausted(*_args: object, **_kwargs: object):  # type: ignore[no-untyped-def]
        raise failure

    monkeypatch.setattr(pdf_extraction.pymupdf, "open", exhausted)
    with pytest.raises(InvalidPdfError) as original:  # the existing function's behaviour
        extract_text_from_pdf(b"%PDF-1.7 anything")
    assert original.value.__cause__ is failure

    with pytest.raises(MemoryError) as excinfo:
        extractor.extract(b"%PDF-1.7 anything")
    assert excinfo.value is failure


def test_a_failed_open_for_another_reason_is_still_an_invalid_document(
    monkeypatch: pytest.MonkeyPatch, extractor: PdfDocumentExtractor
) -> None:
    def refuse(*_args: object, **_kwargs: object):  # type: ignore[no-untyped-def]
        raise RuntimeError("parser detail: salary 100000")

    monkeypatch.setattr(pdf_extraction.pymupdf, "open", refuse)

    with pytest.raises(InvalidDocumentError) as excinfo:
        extractor.extract(b"%PDF-1.7 anything")

    assert str(excinfo.value) == "The uploaded file is not a valid PDF."
    assert isinstance(excinfo.value.__cause__, InvalidPdfError)


def test_pdf_extractor_declares_exactly_the_page_locator() -> None:
    assert PdfDocumentExtractor().locator_types == frozenset({PdfPageLocator})


def test_registry_propagates_pdf_errors_unchanged() -> None:
    with pytest.raises(InvalidDocumentError):
        create_default_registry().extract("pdf", b"not a pdf")
    with pytest.raises(PasswordProtectedDocumentError):
        create_default_registry().extract("pdf", _make_password_protected_pdf())


@pytest.mark.parametrize("data", ["text", None, bytearray(b"%PDF"), memoryview(b"%PDF"), 5])
def test_non_bytes_input_is_a_programming_error(
    data: object, extractor: PdfDocumentExtractor
) -> None:
    with pytest.raises(TypeError, match="bytes"):
        extractor.extract(data)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Independence and isolation from the persistent workflow
# --------------------------------------------------------------------------


def _run_python(code: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(BACKEND_ROOT)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_extraction_package_needs_no_web_database_settings_or_storage(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "import app.services.extraction\n"
        "forbidden = ['fastapi', 'starlette', 'sqlalchemy', 'alembic', 'app.db', "
        "'app.api', 'app.main', 'app.core.config', 'app.services.storage', "
        "'app.services.document_processing', 'app.services.document_ingestion']\n"
        "loaded = [name for name in forbidden if name in sys.modules]\n"
        "print('LOADED:' + ','.join(loaded))\n"
    )

    completed = _run_python(code, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "LOADED:"


def test_application_integrates_universal_extraction_package(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "import app.main\n"
        "print('USES_EXTRACTION:' + str(any(name.startswith('app.services.extraction') "
        "for name in sys.modules)))\n"
    )

    completed = _run_python(code, tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "USES_EXTRACTION:True"
