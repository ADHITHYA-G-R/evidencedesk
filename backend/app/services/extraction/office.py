"""Office Open XML extractors (DOCX, XLSX) built on the standard library.

Both read the ZIP package through ``SafeZipArchive`` (entry, size and
compression-ratio limits) and parse XML with DTD/entity declarations rejected.
Macros (``vbaProject.bin``), embedded objects, external links and images are
never opened; formulas are never evaluated.

DOCX
    Body paragraphs and tables are read in document order (content controls are
    descended into). Paragraph text concatenates runs (``w:t``), tabs and line
    breaks; deleted/moved-from revision text and field instructions are skipped.
    Paragraphs styled as headings (``Heading N``/``Title`` or an explicit
    outline level) start a new block and form the ``SectionInfo`` path.
    Paragraph numbers are 1-based positions among body paragraphs (tables not
    counted); empty paragraphs are numbered but contribute no text. Tables are
    rendered with the tabular renderer (first non-blank row as header); merged
    cells are not expanded.

XLSX
    Worksheets are read in workbook order (chart sheets skipped). Cell values
    come from shared strings, inline strings, booleans, error codes, cached
    formula results and numbers. A formula without a cached result renders as
    ``[formula without cached value]``; the formula itself is never evaluated.
    Numbers formatted as dates (built-in or custom date formats) are rendered
    as ISO dates honouring the 1900/1904 date system. The first non-blank row of
    each sheet is its header; row numbers are worksheet row numbers.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import ClassVar
import xml.etree.ElementTree as ET

from app.services.extraction.errors import InvalidDocumentError
from app.services.extraction.locators import SourceLocator, require_int
from app.services.extraction.model import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
    SectionInfo,
)
from app.services.extraction.safety import (
    SafeZipArchive,
    column_index_to_letters,
    split_cell_reference,
)
from app.services.extraction.tabular import (
    TableRow,
    batch_rows,
    build_header_labels,
    check_cell_length,
    check_table_limits,
    render_table_block,
    split_header_and_data,
)

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

DOCX_EXTRACTOR_NAME = "docx-ooxml-paragraphs"
DOCX_EXTRACTOR_VERSION = "1"
XLSX_EXTRACTOR_NAME = "xlsx-ooxml-rows"
XLSX_EXTRACTOR_VERSION = "1"

DOCX_BLOCK_CHARACTERS = 4_000
DOCX_MAX_PARAGRAPHS = 50_000
DOCX_MAX_TABLES = 500
XLSX_MAX_SHEETS = 100
UNCACHED_FORMULA_MARKER = "[formula without cached value]"

_HEADING_STYLE = re.compile(r"^heading\s*(\d)$")


def _range_text(unit: str, start: int, end: int) -> str:
    return f"{unit} {start}" if start == end else f"{unit}s {start}\u2013{end}"


@dataclass(frozen=True)
class DocxParagraphRangeLocator(SourceLocator):
    """Inclusive range of body paragraphs; paragraph 1 is the first body paragraph."""

    kind: ClassVar[str] = "docx.paragraphs"
    unit: ClassVar[str] = "paragraphs"

    paragraph_start: int
    paragraph_end: int

    def __post_init__(self) -> None:
        require_int(self.paragraph_start, "DocxParagraphRangeLocator.paragraph_start", minimum=1)
        require_int(
            self.paragraph_end, "DocxParagraphRangeLocator.paragraph_end", minimum=self.paragraph_start
        )

    def describe(self) -> str:
        return _range_text("paragraph", self.paragraph_start, self.paragraph_end)


@dataclass(frozen=True)
class DocxTableRowsLocator(SourceLocator):
    """Rows of a body table; ``table_number`` and rows are 1-based, rows inclusive."""

    kind: ClassVar[str] = "docx.table_rows"
    unit: ClassVar[str] = "table_rows"

    table_number: int
    row_start: int
    row_end: int

    def __post_init__(self) -> None:
        require_int(self.table_number, "DocxTableRowsLocator.table_number", minimum=1)
        require_int(self.row_start, "DocxTableRowsLocator.row_start", minimum=1)
        require_int(self.row_end, "DocxTableRowsLocator.row_end", minimum=self.row_start)

    def describe(self) -> str:
        return f"table {self.table_number}, {_range_text('row', self.row_start, self.row_end)}"


@dataclass(frozen=True)
class XlsxRowRangeLocator(SourceLocator):
    """Inclusive worksheet row range (1-based, as shown by spreadsheet software)."""

    kind: ClassVar[str] = "xlsx.rows"
    unit: ClassVar[str] = "rows"

    sheet_name: str
    row_start: int
    row_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.sheet_name, str) or not self.sheet_name:
            raise ValueError("XlsxRowRangeLocator.sheet_name must be a non-empty string.")
        require_int(self.row_start, "XlsxRowRangeLocator.row_start", minimum=1)
        require_int(self.row_end, "XlsxRowRangeLocator.row_end", minimum=self.row_start)

    def describe(self) -> str:
        return f"sheet '{self.sheet_name}', {_range_text('row', self.row_start, self.row_end)}"


# --------------------------------------------------------------------------- DOCX


def _collect_text(element: ET.Element, parts: list[str]) -> None:
    for child in element:
        tag = child.tag
        if tag in {"del", "moveFrom", "instrText", "delText", "rPh", "fldChar"}:
            continue
        if tag == "t":
            parts.append(child.text or "")
        elif tag == "tab":
            parts.append("\t")
        elif tag in {"br", "cr"}:
            parts.append("\n")
        elif tag == "noBreakHyphen":
            parts.append("-")
        else:
            _collect_text(child, parts)


def _element_text(element: ET.Element) -> str:
    parts: list[str] = []
    _collect_text(element, parts)
    return "".join(parts)


def _docx_heading_styles(archive: SafeZipArchive) -> dict[str, int]:
    """styleId -> heading level (0 for Title)."""
    if not archive.has("word/styles.xml"):
        return {}
    root = archive.read_xml("word/styles.xml")
    levels: dict[str, int] = {}
    for style in root.iter("style"):
        style_id = style.get("styleId")
        if not style_id:
            continue
        name_el = style.find("name")
        name = (name_el.get("val") if name_el is not None else "") or ""
        normalized = name.strip().lower()
        match = _HEADING_STYLE.match(normalized)
        if match:
            levels[style_id] = int(match.group(1))
            continue
        if normalized == "title":
            levels[style_id] = 0
            continue
        outline = style.find("pPr/outlineLvl")
        if outline is not None and (outline.get("val") or "").isdigit():
            level = int(outline.get("val")) + 1
            if level <= 9:
                levels[style_id] = level
    return levels


def _paragraph_heading_level(paragraph: ET.Element, heading_styles: dict[str, int]) -> int | None:
    ppr = paragraph.find("pPr")
    if ppr is None:
        return None
    outline = ppr.find("outlineLvl")
    if outline is not None and (outline.get("val") or "").isdigit():
        level = int(outline.get("val")) + 1
        return level if level <= 9 else None
    style = ppr.find("pStyle")
    if style is not None:
        return heading_styles.get(style.get("val") or "")
    return None


def _iter_body_items(container: ET.Element):  # noqa: ANN202
    for child in container:
        if child.tag in {"p", "tbl"}:
            yield child
        elif child.tag in {"sdt", "sdtContent", "customXml", "ins", "moveTo"}:
            yield from _iter_body_items(child)


def _docx_table_rows(table: ET.Element) -> list[TableRow]:
    rows: list[TableRow] = []
    for row_number, tr in enumerate(table.findall("tr"), start=1):
        values: list[str] = []
        for tc in tr.findall("tc"):
            paragraphs = [_element_text(p) for p in tc.iter("p")]
            values.append("\n".join(paragraphs).strip())
        rows.append(TableRow(row_number=row_number, values=tuple(values)))
    return rows


class DocxDocumentExtractor:
    """``DocumentExtractor`` for Word ``.docx`` files."""

    def __init__(self) -> None:
        self._identity = ExtractorIdentity(name=DOCX_EXTRACTOR_NAME, version=DOCX_EXTRACTOR_VERSION)

    @property
    def identity(self) -> ExtractorIdentity:
        return self._identity

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]:
        return frozenset({DocumentFormat.DOCX})

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]:
        return frozenset({DocxParagraphRangeLocator, DocxTableRowsLocator})

    def extract(self, data: bytes) -> NormalizedDocument:
        archive = SafeZipArchive(data, label="DOCX")
        if not archive.has("word/document.xml"):
            raise InvalidDocumentError("The file is not a Word document (word/document.xml missing).")
        root = archive.read_xml("word/document.xml")
        body = root.find("body")
        if body is None:
            raise InvalidDocumentError("The Word document has no body.")
        heading_styles = _docx_heading_styles(archive)

        blocks: list[ExtractedBlock] = []
        heading_stack: list[tuple[int, str]] = []
        pending: list[str] = []
        pending_start: int | None = None
        pending_end = 0
        pending_chars = 0
        pending_section: SectionInfo | None = None
        paragraph_number = 0
        table_number = 0

        def current_section() -> SectionInfo | None:
            path = tuple(text for _, text in heading_stack)
            return SectionInfo(heading_path=path) if path else None

        def flush() -> None:
            nonlocal pending, pending_start, pending_chars
            if pending_start is not None and pending:
                blocks.append(
                    ExtractedBlock(
                        index=len(blocks),
                        text="\n".join(pending),
                        locator=DocxParagraphRangeLocator(
                            paragraph_start=pending_start, paragraph_end=pending_end
                        ),
                        content_type=BlockContentType.TEXT,
                        section=pending_section,
                    )
                )
            pending = []
            pending_start = None
            pending_chars = 0

        for item in _iter_body_items(body):
            if item.tag == "p":
                paragraph_number += 1
                if paragraph_number > DOCX_MAX_PARAGRAPHS:
                    raise InvalidDocumentError(
                        f"The Word document exceeds the limit of {DOCX_MAX_PARAGRAPHS:,} paragraphs."
                    )
                text = _element_text(item)
                level = _paragraph_heading_level(item, heading_styles)
                heading_text = " ".join(text.split())
                if level is not None and heading_text:
                    flush()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                if not text.strip():
                    continue
                if pending and pending_chars + len(text) > DOCX_BLOCK_CHARACTERS:
                    flush()
                if pending_start is None:
                    pending_start = paragraph_number
                    pending_section = current_section()
                pending.append(text)
                pending_end = paragraph_number
                pending_chars += len(text) + 1
            else:
                flush()
                table_number += 1
                if table_number > DOCX_MAX_TABLES:
                    raise InvalidDocumentError(
                        f"The Word document exceeds the limit of {DOCX_MAX_TABLES} tables."
                    )
                rows = _docx_table_rows(item)
                columns = max((len(row.values) for row in rows), default=0)
                check_table_limits(
                    rows=len(rows),
                    columns=columns,
                    cells=sum(len(row.values) for row in rows),
                    label=f"Word table {table_number}",
                )
                for row in rows:
                    for value in row.values:
                        if value:
                            check_cell_length(value, label=f"Word table {table_number}")
                header, data_rows = split_header_and_data(rows)
                if header is None:
                    continue
                headers = build_header_labels(header, columns, str)
                for batch in batch_rows(data_rows) or [[]]:
                    start = batch[0].row_number if batch else header.row_number
                    end = batch[-1].row_number if batch else header.row_number
                    blocks.append(
                        ExtractedBlock(
                            index=len(blocks),
                            text=render_table_block(
                                headers=headers,
                                column_ref=str,
                                rows=batch,
                                context_line=f"Table {table_number}",
                            ),
                            locator=DocxTableRowsLocator(
                                table_number=table_number, row_start=start, row_end=end
                            ),
                            content_type=BlockContentType.TABLE,
                            section=current_section(),
                        )
                    )
        flush()

        if not blocks:
            blocks.append(
                ExtractedBlock(
                    index=0,
                    text="",
                    locator=DocxParagraphRangeLocator(
                        paragraph_start=1, paragraph_end=max(1, paragraph_number)
                    ),
                )
            )
        return NormalizedDocument(
            document_format=DocumentFormat.DOCX,
            mime_type=DOCX_MIME_TYPE,
            extractor=self._identity,
            blocks=tuple(blocks),
        )


# --------------------------------------------------------------------------- XLSX

_BUILTIN_DATE_FORMAT_IDS = frozenset(
    list(range(14, 23)) + list(range(27, 37)) + list(range(45, 48)) + list(range(50, 59))
)
_QUOTED_OR_BRACKETED = re.compile(r'"[^"]*"|\[[^\]]*\]|\\.')


def _is_date_format_code(code: str) -> bool:
    stripped = _QUOTED_OR_BRACKETED.sub("", code).lower()
    if not stripped or stripped == "general":
        return False
    return any(token in stripped for token in ("d", "m", "y", "h", "s")) and not any(
        token in stripped for token in ("0", "#", "?")
    )


def _xlsx_date_styles(archive: SafeZipArchive) -> list[bool]:
    """Per ``cellXfs`` index: whether the number format renders a date/time."""
    if not archive.has("xl/styles.xml"):
        return []
    root = archive.read_xml("xl/styles.xml")
    custom: dict[int, str] = {}
    num_fmts = root.find("numFmts")
    if num_fmts is not None:
        for fmt in num_fmts.findall("numFmt"):
            try:
                custom[int(fmt.get("numFmtId", ""))] = fmt.get("formatCode", "")
            except ValueError:
                continue
    result: list[bool] = []
    cell_xfs = root.find("cellXfs")
    if cell_xfs is None:
        return result
    for xf in cell_xfs.findall("xf"):
        try:
            fmt_id = int(xf.get("numFmtId", "0"))
        except ValueError:
            fmt_id = 0
        if fmt_id in custom:
            result.append(_is_date_format_code(custom[fmt_id]))
        else:
            result.append(fmt_id in _BUILTIN_DATE_FORMAT_IDS)
    return result


def _xlsx_shared_strings(archive: SafeZipArchive) -> list[str]:
    if not archive.has("xl/sharedStrings.xml"):
        return []
    root = archive.read_xml("xl/sharedStrings.xml")
    return [_element_text(si) for si in root.findall("si")]


def _format_number(raw: str) -> str:
    try:
        value = float(raw)
    except ValueError:
        return raw
    if value != value or value in (float("inf"), float("-inf")):
        return raw
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return repr(value)


def _serial_to_iso(raw: str, *, date1904: bool) -> str:
    try:
        serial = float(raw)
    except ValueError:
        return raw
    if serial < 0 or serial > 2_958_465:
        return _format_number(raw)
    base = datetime(1904, 1, 1) if date1904 else datetime(1899, 12, 30)
    if not date1904 and serial < 61:
        serial += 1  # Excel's fictitious 1900-02-29
    moment = base + timedelta(days=serial)
    moment = moment.replace(microsecond=0) if moment.microsecond < 500_000 else (
        moment + timedelta(seconds=1)
    ).replace(microsecond=0)
    if moment.hour == 0 and moment.minute == 0 and moment.second == 0 and float(raw).is_integer():
        return moment.date().isoformat()
    if serial < 1:
        return moment.time().isoformat()
    return moment.isoformat(sep=" ")


def _xlsx_cell_value(
    cell: ET.Element, *, shared: list[str], date_styles: list[bool], date1904: bool
) -> str | None:
    cell_type = cell.get("t", "n")
    value_el = cell.find("v")
    raw = value_el.text if value_el is not None else None
    has_formula = cell.find("f") is not None
    if cell_type == "inlineStr":
        inline = cell.find("is")
        return _element_text(inline) if inline is not None else None
    if raw is None:
        return UNCACHED_FORMULA_MARKER if has_formula else None
    if cell_type == "s":
        try:
            return shared[int(raw)]
        except (ValueError, IndexError) as exc:
            raise InvalidDocumentError("The workbook references a missing shared string.") from exc
    if cell_type == "b":
        return "TRUE" if raw.strip() == "1" else "FALSE"
    if cell_type in {"e", "str", "d"}:
        return raw
    try:
        style_index = int(cell.get("s", "0"))
    except ValueError:
        style_index = 0
    if 0 <= style_index < len(date_styles) and date_styles[style_index]:
        return _serial_to_iso(raw, date1904=date1904)
    return _format_number(raw)


def _resolve_sheet_target(target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join("xl", target))


class XlsxDocumentExtractor:
    """``DocumentExtractor`` for Excel ``.xlsx`` workbooks."""

    def __init__(self) -> None:
        self._identity = ExtractorIdentity(name=XLSX_EXTRACTOR_NAME, version=XLSX_EXTRACTOR_VERSION)

    @property
    def identity(self) -> ExtractorIdentity:
        return self._identity

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]:
        return frozenset({DocumentFormat.XLSX})

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]:
        return frozenset({XlsxRowRangeLocator})

    def extract(self, data: bytes) -> NormalizedDocument:
        archive = SafeZipArchive(data, label="XLSX")
        if not archive.has("xl/workbook.xml"):
            raise InvalidDocumentError("The file is not an Excel workbook (xl/workbook.xml missing).")
        workbook = archive.read_xml("xl/workbook.xml")
        workbook_pr = workbook.find("workbookPr")
        date1904 = workbook_pr is not None and (workbook_pr.get("date1904") or "").lower() in {
            "1",
            "true",
        }

        targets: dict[str, str] = {}
        if archive.has("xl/_rels/workbook.xml.rels"):
            rels = archive.read_xml("xl/_rels/workbook.xml.rels")
            for rel in rels.findall("Relationship"):
                if (rel.get("TargetMode") or "").lower() == "external":
                    continue
                if (rel.get("Type") or "").endswith("/worksheet"):
                    targets[rel.get("Id", "")] = _resolve_sheet_target(rel.get("Target", ""))

        sheets_el = workbook.find("sheets")
        sheet_entries = sheets_el.findall("sheet") if sheets_el is not None else []
        if len(sheet_entries) > XLSX_MAX_SHEETS:
            raise InvalidDocumentError(f"The workbook exceeds the limit of {XLSX_MAX_SHEETS} sheets.")

        shared = _xlsx_shared_strings(archive)
        date_styles = _xlsx_date_styles(archive)
        blocks: list[ExtractedBlock] = []
        total_cells = 0

        for entry in sheet_entries:
            name = entry.get("name") or "Sheet"
            target = targets.get(entry.get("id", ""))
            if target is None or not archive.has(target):
                continue
            hidden = (entry.get("state") or "visible").lower() != "visible"
            sheet_root = archive.read_xml(target)
            sheet_data = sheet_root.find("sheetData")
            rows: list[TableRow] = []
            max_column = 0
            next_row = 1
            for row_el in sheet_data.findall("row") if sheet_data is not None else []:
                try:
                    row_number = int(row_el.get("r", next_row))
                except ValueError:
                    row_number = next_row
                next_row = row_number + 1
                values: dict[int, str] = {}
                next_column = 1
                for cell in row_el.findall("c"):
                    parsed = split_cell_reference(cell.get("r", "")) if cell.get("r") else None
                    column = parsed[0] if parsed else next_column
                    next_column = column + 1
                    value = _xlsx_cell_value(
                        cell, shared=shared, date_styles=date_styles, date1904=date1904
                    )
                    if value is None or value == "":
                        continue
                    check_cell_length(value, label=f"sheet '{name}'")
                    values[column] = value
                    total_cells += 1
                if not values:
                    continue
                max_column = max(max_column, max(values))
                check_table_limits(
                    rows=row_number, columns=max_column, cells=total_cells, label=f"sheet '{name}'"
                )
                width = max(values)
                rows.append(
                    TableRow(
                        row_number=row_number,
                        values=tuple(values.get(position) for position in range(1, width + 1)),
                    )
                )

            context = f"Sheet: {name}" + (" (hidden)" if hidden else "")
            section = SectionInfo(heading_path=(name,)) if name.strip() else None
            header, data_rows = split_header_and_data(rows)
            if header is None:
                blocks.append(
                    ExtractedBlock(
                        index=len(blocks),
                        text="",
                        locator=XlsxRowRangeLocator(sheet_name=name, row_start=1, row_end=1),
                        content_type=BlockContentType.TABLE,
                        section=section,
                    )
                )
                continue
            headers = build_header_labels(header, max_column, column_index_to_letters)
            for batch in batch_rows(data_rows) or [[]]:
                start = batch[0].row_number if batch else header.row_number
                end = batch[-1].row_number if batch else header.row_number
                blocks.append(
                    ExtractedBlock(
                        index=len(blocks),
                        text=render_table_block(
                            headers=headers,
                            column_ref=column_index_to_letters,
                            rows=batch,
                            context_line=context,
                        ),
                        locator=XlsxRowRangeLocator(sheet_name=name, row_start=start, row_end=end),
                        content_type=BlockContentType.TABLE,
                        section=section,
                    )
                )

        if not blocks:
            raise InvalidDocumentError("The workbook contains no readable worksheets.")
        return NormalizedDocument(
            document_format=DocumentFormat.XLSX,
            mime_type=XLSX_MIME_TYPE,
            extractor=self._identity,
            blocks=tuple(blocks),
        )
