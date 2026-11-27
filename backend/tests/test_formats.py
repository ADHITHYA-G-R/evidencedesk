"""TXT, CSV, DOCX and XLSX extraction, safety limits and end-to-end processing."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from app.main import app
from app.services.extraction import (
    DocumentFormat,
    InvalidDocumentError,
    create_default_registry,
    deserialize_versioned_locator,
    serialize_versioned_locator,
)
from app.services.extraction import tabular
from app.services.extraction.office import UNCACHED_FORMULA_MARKER
from app.services.retrieval import retrieve_evidence
from tests.sprint2_support import (
    ApiEnv,
    Cell,
    build_api_env,
    docx_paragraph,
    docx_table,
    make_docx,
    make_pdf,
    make_xlsx,
)


def _extract(fmt: str, data: bytes):  # noqa: ANN202
    return create_default_registry().extract(fmt, data)


# --------------------------------------------------------------------------- TXT


def test_txt_blocks_reproduce_text_exactly_with_line_ranges() -> None:
    lines = [f"Line {i}: delivery note entry." for i in range(1, 131)]
    text = "\r\n".join(lines[:70]) + "\r\n\r\n" + "\n".join(lines[70:]) + "\n"
    document = _extract("txt", text.encode("utf-8"))

    assert "".join(block.text for block in document.blocks) == text
    assert document.blocks[0].locator.line_start == 1
    previous_end = 0
    for block in document.blocks:
        assert block.locator.line_start == previous_end + 1
        previous_end = block.locator.line_end
    assert previous_end == 131
    assert document.blocks[0].locator.describe().startswith("lines 1")


def test_txt_accepts_bom_marked_utf16_and_rejects_undeclared_legacy_encodings() -> None:
    utf16 = "Approval memo AP-17\n".encode("utf-16")
    assert _extract("txt", utf16).blocks[0].text == "Approval memo AP-17\n"

    with pytest.raises(InvalidDocumentError, match="UTF-8"):
        _extract("txt", "Café total €40".encode("cp1252"))
    with pytest.raises(InvalidDocumentError, match="binary"):
        _extract("txt", b"abc\x00def")


# --------------------------------------------------------------------------- CSV


def test_csv_pairs_values_with_headers_and_keeps_missing_values_explicit() -> None:
    data = (
        "Invoice,Vendor,Amount,Approved By\n"
        "INV-001,Acme Ltd,4500,J. Rao\n"
        'INV-002,"Beta, Inc",=SUM(A1:A9),\n'
        'INV-003,Gamma,"1,200","line one\nline two"\n'
    ).encode("utf-8")
    document = _extract("csv", data)
    block = document.blocks[0]

    assert block.content_type.value == "table"
    assert block.text.splitlines()[0] == "Columns: 1 = Invoice | 2 = Vendor | 3 = Amount | 4 = Approved By"
    assert "Row 2 | Invoice: INV-001 | Vendor: Acme Ltd | Amount: 4500 | Approved By: J. Rao" in block.text
    # Formula-like text is data, never evaluated; empty cells are explicit.
    assert "Amount: =SUM(A1:A9) | Approved By: [empty]" in block.text
    # Embedded newlines stay on one line; record numbering follows CSV records.
    assert "Row 4 | Invoice: INV-003 | Vendor: Gamma | Amount: 1,200 | Approved By: line one\\nline two" in block.text
    assert block.locator.describe() == "rows 2\u20134"


def test_csv_semicolon_dialect_and_row_batching() -> None:
    rows = ["Site;Reading"] + [f"S{i};{i}.5" for i in range(1, 46)]
    document = _extract("csv", ("\n".join(rows) + "\n").encode("utf-8"))

    assert len(document.blocks) == 3  # 45 data rows / 20 per block
    assert all(b.text.startswith("Columns: 1 = Site | 2 = Reading") for b in document.blocks)
    assert document.blocks[0].locator.row_start == 2
    assert document.blocks[-1].locator.row_end == 46


def test_csv_limits_raise_explicit_errors_instead_of_truncating(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tabular, "MAX_TABLE_COLUMNS", 3)
    with pytest.raises(InvalidDocumentError, match="columns"):
        _extract("csv", b"a,b,c,d\n1,2,3,4\n")
    monkeypatch.undo()

    huge_cell = "x" * (tabular.MAX_CELL_CHARACTERS + 10)
    with pytest.raises(InvalidDocumentError):
        _extract("csv", f"h\n{huge_cell}\n".encode("utf-8"))


# --------------------------------------------------------------------------- DOCX


def test_docx_preserves_order_headings_tables_and_ignores_deleted_text() -> None:
    body = (
        docx_paragraph("Supply Agreement", style="Title")
        + docx_paragraph("1. Payment", style="Heading1")
        + docx_paragraph("Invoices are payable within 30 days.")
        + f'<w:p><w:r><w:t>Retained text.</w:t></w:r><w:del><w:r><w:delText>DELETED CLAUSE</w:delText></w:r></w:del></w:p>'
        + docx_paragraph("")
        + docx_table([["Milestone", "Amount"], ["Delivery", "USD 4,500"], ["Acceptance", ""]])
        + docx_paragraph("2. Approval", style="Heading1")
        + docx_paragraph("Approved by the board on 2024-03-01.")
    )
    document = _extract("docx", make_docx(body))
    texts = [b.text for b in document.blocks]

    assert "DELETED CLAUSE" not in "\n".join(texts)
    assert document.blocks[0].text == "Supply Agreement"
    payment = document.blocks[1]
    assert payment.text == "1. Payment\nInvoices are payable within 30 days.\nRetained text."
    assert payment.section.heading_path == ("Supply Agreement", "1. Payment")
    assert payment.locator.describe() == "paragraphs 2\u20134"
    table = document.blocks[2]
    assert table.content_type.value == "table"
    assert table.locator.describe() == "table 1, rows 2\u20133"
    assert "Row 3 | Milestone: Acceptance | Amount: [empty]" in table.text
    approval = document.blocks[3]
    assert approval.section.heading_path == ("Supply Agreement", "2. Approval")
    # Empty paragraph 5 is counted: the approval heading is paragraph 6.
    assert approval.locator.paragraph_start == 6


def test_docx_rejects_dtd_entities_non_zip_and_missing_parts() -> None:
    evil = make_docx(docx_paragraph("x")).replace(b"", b"")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "word/document.xml",
            '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x "boom">]>'
            f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            "<w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>",
        )
    with pytest.raises(InvalidDocumentError, match="DTD"):
        _extract("docx", buffer.getvalue())
    with pytest.raises(InvalidDocumentError):
        _extract("docx", b"plain text pretending to be docx")
    with pytest.raises(InvalidDocumentError, match="document.xml"):
        _extract("docx", make_xlsx([("S", [["a"]])]))
    assert _extract("docx", evil).blocks[0].text == "x"


def test_office_archive_bomb_ratio_is_rejected() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<a/>")
        archive.writestr("word/media/padding.bin", b"\x00" * (4 * 1024 * 1024))
    with pytest.raises(InvalidDocumentError, match="compression ratio"):
        _extract("docx", buffer.getvalue())


# --------------------------------------------------------------------------- XLSX


def test_xlsx_sheets_headers_dates_formulas_and_hidden_state() -> None:
    workbook = make_xlsx(
        [
            (
                "Payments",
                [
                    ["Date", "Vendor", "Amount", "Approved"],
                    [Cell("45292", kind="n", style=1), "Acme", Cell("4500", kind="n"), Cell("1", kind="b")],
                    # Cached result 7 is reported even though 1+1 would be 2: never evaluated.
                    [Cell("45293.5", kind="n", style=2), "Beta", Cell("7", kind="f", formula="1+1"), None],
                    [None, "Gamma", Cell("", kind="f", formula="B2*2"), Cell("#DIV/0!", kind="e")],
                ],
            ),
            ("Notes", [["Note"], ["Variance requires review"]]),
        ],
        hidden={"Notes"},
    )
    document = _extract("xlsx", workbook)
    payments, notes = document.blocks

    assert payments.locator.describe() == "sheet 'Payments', rows 2\u20134"
    assert payments.section.heading_path == ("Payments",)
    lines = payments.text.splitlines()
    assert lines[0] == "Sheet: Payments"
    assert lines[1] == "Columns: A = Date | B = Vendor | C = Amount | D = Approved"
    assert lines[2] == "Row 2 | Date: 2024-01-01 | Vendor: Acme | Amount: 4500 | Approved: TRUE"
    assert lines[3] == "Row 3 | Date: 2024-01-02 12:00:00 | Vendor: Beta | Amount: 7 | Approved: [empty]"
    assert lines[4] == f"Row 4 | Date: [empty] | Vendor: Gamma | Amount: {UNCACHED_FORMULA_MARKER} | Approved: #DIV/0!"
    assert notes.text.startswith("Sheet: Notes (hidden)")


def test_xlsx_ignores_external_relationships_and_enforces_row_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    external = (
        '<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/externalLink" Target="https://example.invalid/x.xlsx" TargetMode="External"/>'
    )
    workbook = make_xlsx([("S", [["H"], ["v"]])], extra_rels=external)
    assert "Row 2 | H: v" in _extract("xlsx", workbook).blocks[0].text

    monkeypatch.setattr(tabular, "MAX_TABLE_ROWS", 5)
    big = make_xlsx([("S", [["H"]] + [[f"r{i}"] for i in range(10)])])
    with pytest.raises(InvalidDocumentError, match="rows"):
        _extract("xlsx", big)


def test_new_locators_round_trip_through_versioned_serialization() -> None:
    samples = [
        _extract("txt", b"a\nb\n").blocks[0].locator,
        _extract("csv", b"h\n1\n").blocks[0].locator,
        _extract("docx", make_docx(docx_paragraph("p"))).blocks[0].locator,
        _extract("docx", make_docx(docx_table([["h"], ["v"]]))).blocks[0].locator,
        _extract("xlsx", make_xlsx([("Q3 Budget", [["h"], ["v"]])])).blocks[0].locator,
    ]
    for locator in samples:
        assert deserialize_versioned_locator(serialize_versioned_locator(locator)) == locator


# --------------------------------------------------------------------------- API end to end


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def test_all_formats_upload_process_and_retrieve_with_verified_provenance(env: ApiEnv) -> None:
    files = [
        ("files", ("contract.pdf", make_pdf(["Payment term is 30 days for invoice INV-PDF-1."]), "application/pdf")),
        ("files", ("memo.txt", b"Memo: invoice INV-TXT-2 approved pending board sign-off.\n", "text/plain")),
        ("files", ("ledger.csv", b"Invoice,Amount\nINV-CSV-3,4500\n", "text/csv")),
        (
            "files",
            (
                "agreement.docx",
                make_docx(docx_paragraph("Terms", style="Heading1") + docx_paragraph("Invoice INV-DOCX-4 is due.")),
                "application/octet-stream",
            ),
        ),
        ("files", ("budget.xlsx", make_xlsx([("Budget", [["Invoice", "Amount"], ["INV-XLSX-5", Cell("900", kind="n")]])]), "application/octet-stream")),
    ]
    with TestClient(app) as client:
        response = client.post("/documents/batch", files=files)
        assert response.status_code == 201, response.text
        uploaded = response.json()["uploaded"]
        assert response.json()["failed"] == []
        assert {d["document_format"] for d in uploaded} == {"pdf", "txt", "csv", "docx", "xlsx"}

        for doc in uploaded:
            processed = client.post(f"/documents/{doc['id']}/process")
            assert processed.status_code == 200, processed.text
            evidence = client.get(f"/documents/{doc['id']}/evidence").json()
            assert evidence["chunks"], doc["filename"]
            assert all(chunk["provenance_verified"] for chunk in evidence["chunks"])
            assert all(block["location_label"] for block in evidence["blocks"])

        formats = client.get("/documents/formats").json()
        assert [f["extension"] for f in formats] == [".pdf", ".docx", ".xlsx", ".csv", ".txt"]

    with env.session_factory() as session:
        result = retrieve_evidence(session, "INV-XLSX-5 amount")
        top = result.evidences[0]
        assert top.filename == "budget.xlsx"
        assert top.locator.describe() == "sheet 'Budget', row 2"
        assert "Invoice: INV-XLSX-5 | Amount: 900" in top.text


def test_upload_rejects_mislabelled_unsupported_and_undecodable_files(env: ApiEnv) -> None:
    with TestClient(app) as client:
        response = client.post(
            "/documents/batch",
            files=[
                ("files", ("fake.docx", b"just text", "application/octet-stream")),
                ("files", ("legacy.doc", b"\xd0\xcf\x11\xe0", "application/msword")),
                ("files", ("latin.txt", "Total €40".encode("cp1252"), "text/plain")),
                ("files", ("macro.xlsm", b"PK\x03\x04", "application/octet-stream")),
                ("files", ("ok.txt", b"A valid note.\n", "text/plain")),
            ],
        )
    assert response.status_code == 201
    failures = {item["filename"]: item["detail"] for item in response.json()["failed"]}
    assert "not a valid Word (DOCX) file" in failures["fake.docx"]
    assert "Unsupported file type" in failures["legacy.doc"]
    assert "UTF-8" in failures["latin.txt"]
    assert "Unsupported file type" in failures["macro.xlsm"]
    assert [d["filename"] for d in response.json()["uploaded"]] == ["ok.txt"]
    assert sorted(p.name.split(".")[-1] for p in env.uploads_dir.iterdir()) == ["txt"]
