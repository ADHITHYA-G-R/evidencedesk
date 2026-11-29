"""PDF table blocks: row/header/unit associations, cell-text fidelity and honest limits.

Inputs are the bundled synthetic sample PDFs and PDFs generated here. No OCR is involved.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from sqlalchemy import select

from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.services import pdf_extraction
from app.services.extraction import BlockContentType, PdfDocumentExtractor, PdfPageLocator
from tests.sprint2_support import ApiEnv, build_api_env

SAMPLES = Path(__file__).resolve().parents[2] / "sample_documents"
FIELD_STUDY = SAMPLES / "05_field_study_edge_cases.pdf"
INCIDENT = SAMPLES / "04_data_centre_incident_report.pdf"

pytestmark = pytest.mark.skipif(not FIELD_STUDY.exists(), reason="sample_documents not present")


def _tables(data: bytes) -> list:
    return [b for b in PdfDocumentExtractor().extract(data).blocks if b.content_type is BlockContentType.TABLE]


def test_rows_keep_header_value_and_unit_associations() -> None:
    (table,) = _tables(FIELD_STUDY.read_bytes())
    assert table.locator == PdfPageLocator(page_number=1)
    lines = table.text.splitlines()
    assert lines[0].startswith("Table 1 (page 1")
    assert lines[1] == "Columns: 1 = Sample | 2 = pH | 3 = Conductivity (µS/cm) | 4 = Note"
    assert "Row 2 | Sample: A-01 | pH: 7.02 | Conductivity (µS/cm): 118 | Note: Control" in lines
    # The documented missing values stay exactly as printed; nothing is filled in.
    assert "Row 4 | Sample: B-01 | pH: N/A | Conductivity (µS/cm): — | Note: Instrument fault" in lines


def test_cell_text_comes_from_page_text_not_the_table_finder_strings() -> None:
    # PyMuPDF's own cell strings for this table read "702\n." for 7.02; that must never surface.
    text = _tables(FIELD_STUDY.read_bytes())[0].text
    assert "702" not in text.replace("7.02", "")
    page_text = pymupdf.open(stream=FIELD_STUDY.read_bytes(), filetype="pdf")[0].get_text("text")
    normalized = " ".join(page_text.split())
    for value in ("A-01", "7.02", "6.98", "Instrument fault", "Conductivity (µS/cm)"):
        assert value in normalized and value in text


def test_action_table_associates_owner_and_target_date() -> None:
    texts = [t.text for t in _tables(INCIDENT.read_bytes())]
    assert any(
        "Action: Test automatic pump switchover | Owner: Controls team | Target date: 22 Oct 2026 | Status: Open"
        in text
        for text in texts
    )


def test_page_text_blocks_are_unchanged_and_tables_follow_their_page() -> None:
    data = INCIDENT.read_bytes()
    normalized = PdfDocumentExtractor().extract(data)
    existing = pdf_extraction.extract_text_from_pdf(data)
    kinds = [(b.content_type, b.locator.page_number) for b in normalized.blocks]
    assert kinds == [
        (BlockContentType.TEXT, 1),
        (BlockContentType.TABLE, 1),
        (BlockContentType.TEXT, 2),
        (BlockContentType.TABLE, 2),
    ]
    text_blocks = [b.text for b in normalized.blocks if b.content_type is BlockContentType.TEXT]
    assert text_blocks == [page.text for page in existing.pages]


def _ruled_table_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    rows = [("Item", "Qty (kg)"), ("Copper", "12.5"), ("Zinc", "3.0")]
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            rect = pymupdf.Rect(72 + c * 150, 100 + r * 30, 72 + (c + 1) * 150, 130 + r * 30)
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 6, rect.y0 + 20), value, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def _unruled_columns_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    for r, (a, b) in enumerate([("Item", "Qty (kg)"), ("Copper", "12.5"), ("Zinc", "3.0")]):
        page.insert_text((72, 100 + r * 20), a, fontsize=11)
        page.insert_text((222, 100 + r * 20), b, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_a_ruled_table_is_detected_and_plain_columns_are_honestly_not() -> None:
    (table,) = _tables(_ruled_table_pdf())
    assert "Row 2 | Item: Copper | Qty (kg): 12.5" in table.text
    assert "Row 3 | Item: Zinc | Qty (kg): 3.0" in table.text
    # PyMuPDF proposes a table for these unruled columns too; without drawn rules it is left as
    # page text, because reading the first line as a header could invent associations.
    assert _tables(_unruled_columns_pdf()) == []


class _FakeTable:
    bbox = (0, 0, 100, 100)

    def __init__(self, rows: list[list[object]]) -> None:
        self.rows = [type("Row", (), {"cells": cells})() for cells in rows]


class _FakePage:
    """Table finder stand-in: cell 'rectangles' are the strings the clipped text extraction returns."""

    def __init__(self, rows: list[list[object]], *, ruled: bool = True) -> None:
        self._rows = rows
        self._ruled = ruled

    def find_tables(self):  # noqa: ANN201
        return type("Found", (), {"tables": [_FakeTable(self._rows)]})()

    def get_drawings(self) -> list[dict]:
        return [{"rect": (0, y, 100, y + 1)} for y in range(0, 100, 20)] if self._ruled else []

    def get_text(self, _mode: str, clip: object = None) -> str:
        return str(clip)


def test_a_table_with_any_cell_text_absent_from_the_page_is_dropped() -> None:
    page_text = "Item Qty\nCopper 12.5"
    kept = pdf_extraction._page_tables(_FakePage([["Item", "Qty"], ["Copper", "12.5"]]), page_text)
    assert [t.rows for t in kept] == [(("Item", "Qty"), ("Copper", "12.5"))]
    garbled = pdf_extraction._page_tables(_FakePage([["Item", "Qty"], ["Copper", "125."]]), page_text)
    assert garbled == ()
    unruled = pdf_extraction._page_tables(_FakePage([["Item", "Qty"], ["Copper", "12.5"]], ruled=False), page_text)
    assert unruled == ()


def test_merged_cells_are_marked_not_filled() -> None:
    kept = pdf_extraction._page_tables(_FakePage([["Region", "Q1", "Q2"], ["North", None, "40"]]), "Region Q1 Q2 North 40")
    assert kept[0].rows[1] == ("North", pdf_extraction.MERGED_CELL_MARKER, "40")


def test_detector_failures_and_long_documents_fall_back_to_page_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(_FakePage):
        def find_tables(self):  # noqa: ANN201
            raise RuntimeError("detector failure")

    assert pdf_extraction._page_tables(Broken([]), "text") == ()

    monkeypatch.setattr(pdf_extraction, "MAX_TABLE_DETECTION_PAGES", 1)
    result = pdf_extraction.extract_text_from_pdf(INCIDENT.read_bytes(), detect_tables=True)
    assert result.tables_detected is False and all(page.tables == () for page in result.pages)
    assert _tables(INCIDENT.read_bytes()) == []


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yield from build_api_env(tmp_path, monkeypatch)


def test_processing_counts_pages_not_blocks_and_stores_table_chunks(env: ApiEnv) -> None:
    from starlette.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.post(
            "/documents", files={"file": (INCIDENT.name, INCIDENT.read_bytes(), "application/pdf")}
        )
        assert response.status_code == 201, response.text
        doc_id = response.json()["id"]
        assert client.post(f"/documents/{doc_id}/process").status_code == 200
    with env.session_factory() as session:
        document = session.get(Document, doc_id)
        assert document is not None and document.total_pages == 2
        assert document.extractor_version == "2"
        kinds = session.scalars(select(DocumentChunk.content_type).where(DocumentChunk.document_id == doc_id)).all()
        assert "table" in kinds and "text" in kinds
