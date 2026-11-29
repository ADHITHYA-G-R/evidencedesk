"""Synthetic document builders and an isolated, migrated API environment.

Everything here is synthetic: no real organizational documents are used, and
databases/upload directories live under pytest's temporary directory.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import pymupdf
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.db import session as db_session
from app.db.session import create_database_engine, create_write_session_factory, get_db
from app.main import app
from app.services import document_processing, storage

BACKEND_ROOT = Path(__file__).resolve().parents[1]

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
S_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text_val in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text_val)
        return doc.tobytes()
    finally:
        doc.close()


def _zip(members: dict[str, str | bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def docx_paragraph(text: str, *, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f'<w:p>{ppr}<w:r><w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'


def docx_table(rows: list[list[str]]) -> str:
    body = "".join(
        "<w:tr>"
        + "".join(f"<w:tc>{docx_paragraph(cell)}</w:tc>" for cell in row)
        + "</w:tr>"
        for row in rows
    )
    return f"<w:tbl>{body}</w:tbl>"


def make_docx(body_xml: str, *, extra_members: dict[str, str | bytes] | None = None) -> bytes:
    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}"><w:body>{body_xml}</w:body></w:document>'
    )
    styles = (
        f'<?xml version="1.0" encoding="UTF-8"?><w:styles xmlns:w="{W_NS}">'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/></w:style>'
        "</w:styles>"
    )
    members: dict[str, str | bytes] = {
        "[Content_Types].xml": '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        "word/document.xml": document,
        "word/styles.xml": styles,
    }
    members.update(extra_members or {})
    return _zip(members)


@dataclass(frozen=True)
class Cell:
    value: str
    kind: str = "s"  # s (shared string), n (number), b (bool), f (formula), e (error)
    style: int = 0
    formula: str | None = None


def make_xlsx(
    sheets: list[tuple[str, list[list[Cell | str | None]]]],
    *,
    hidden: set[str] | None = None,
    date1904: bool = False,
    extra_rels: str = "",
) -> bytes:
    shared: list[str] = []
    sheet_xml: list[str] = []
    for _name, rows in sheets:
        row_parts: list[str] = []
        for r_index, row in enumerate(rows, start=1):
            cells: list[str] = []
            for c_index, raw in enumerate(row, start=1):
                if raw is None:
                    continue
                cell = Cell(raw) if isinstance(raw, str) else raw
                letters = ""
                n = c_index
                while n:
                    n, rem = divmod(n - 1, 26)
                    letters = chr(65 + rem) + letters
                ref = f"{letters}{r_index}"
                style_attr = f' s="{cell.style}"' if cell.style else ""
                if cell.kind == "s":
                    shared.append(cell.value)
                    cells.append(f'<c r="{ref}" t="s"{style_attr}><v>{len(shared) - 1}</v></c>')
                elif cell.kind == "b":
                    cells.append(f'<c r="{ref}" t="b"><v>{cell.value}</v></c>')
                elif cell.kind == "e":
                    cells.append(f'<c r="{ref}" t="e"><v>{escape(cell.value)}</v></c>')
                elif cell.kind == "f":
                    cached = f"<v>{escape(cell.value)}</v>" if cell.value != "" else ""
                    cells.append(f'<c r="{ref}"{style_attr}><f>{escape(cell.formula or "")}</f>{cached}</c>')
                else:
                    cells.append(f'<c r="{ref}"{style_attr}><v>{cell.value}</v></c>')
            row_parts.append(f'<row r="{r_index}">{"".join(cells)}</row>')
        sheet_xml.append(
            f'<?xml version="1.0"?><worksheet xmlns="{S_NS}"><sheetData>{"".join(row_parts)}</sheetData></worksheet>'
        )
    hidden = hidden or set()
    sheet_entries = "".join(
        f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"'
        + (' state="hidden"' if name in hidden else "")
        + "/>"
        for i, (name, _rows) in enumerate(sheets, start=1)
    )
    workbook = (
        f'<?xml version="1.0"?><workbook xmlns="{S_NS}" xmlns:r="{R_NS}">'
        + (f'<workbookPr date1904="1"/>' if date1904 else "")
        + f"<sheets>{sheet_entries}</sheets></workbook>"
    )
    rels = (
        f'<?xml version="1.0"?><Relationships xmlns="{PKG_REL_NS}">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="{R_NS}/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)
        )
        + extra_rels
        + "</Relationships>"
    )
    shared_xml = (
        f'<?xml version="1.0"?><sst xmlns="{S_NS}">'
        + "".join(f"<si><t>{escape(s)}</t></si>" for s in shared)
        + "</sst>"
    )
    styles = (
        f'<?xml version="1.0"?><styleSheet xmlns="{S_NS}">'
        '<numFmts><numFmt numFmtId="164" formatCode="yyyy-mm-dd"/></numFmts>'
        '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/><xf numFmtId="4"/></cellXfs>'
        "</styleSheet>"
    )
    members: dict[str, str | bytes] = {
        "xl/workbook.xml": workbook,
        "xl/_rels/workbook.xml.rels": rels,
        "xl/sharedStrings.xml": shared_xml,
        "xl/styles.xml": styles,
    }
    for i, xml in enumerate(sheet_xml, start=1):
        members[f"xl/worksheets/sheet{i}.xml"] = xml
    return _zip(members)


@dataclass
class ApiEnv:
    project_root: Path
    uploads_dir: Path
    session_factory: sessionmaker[Session]
    db_path: Path
    engine: Engine


def build_api_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ApiEnv]:
    project_root = tmp_path / "proj"
    uploads_dir = project_root / "data" / "uploads"
    uploads_dir.mkdir(parents=True)
    db_path = project_root / "data" / "sprint2.db"

    monkeypatch.setattr(storage, "PROJECT_ROOT", project_root)
    monkeypatch.setattr(storage, "UPLOAD_DIRECTORY", uploads_dir)
    monkeypatch.setattr(settings, "embedding_provider", "none")
    monkeypatch.setattr(settings, "llm_provider", "none")
    monkeypatch.setenv("EVIDENCEDESK_DATABASE_URL", f"sqlite:///{db_path}")

    cfg = Config(str(BACKEND_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(BACKEND_ROOT / "alembic"))
    command.upgrade(cfg, "head")

    engine = create_database_engine(f"sqlite:///{db_path}")
    session_factory = create_write_session_factory(engine)
    monkeypatch.setattr(document_processing, "SessionLocal", session_factory)
    monkeypatch.setattr(db_session, "engine", engine)

    def _override_get_db():
        with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield ApiEnv(
            project_root=project_root,
            uploads_dir=uploads_dir,
            session_factory=session_factory,
            db_path=db_path,
            engine=engine,
        )
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()
