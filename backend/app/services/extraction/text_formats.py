"""Plain-text (TXT) and delimited-text (CSV) extractors.

TXT
    Strict UTF-8 / BOM-marked UTF-16 decoding. Lines are grouped into blocks,
    preferring to break at blank lines; concatenating every block's text
    reproduces the decoded file exactly (line endings included). Locators are
    1-based inclusive physical line ranges (``\\r\\n``, ``\\r`` and ``\\n`` each end
    one line).

CSV
    Parsed with the standard ``csv`` module (dialect sniffed among ``,`` ``;``
    tab and ``|``; quoted fields may span lines). The first non-blank record is
    the header. Data records are rendered in batches with
    ``app.services.extraction.tabular`` so every value keeps its header.
    Locators are 1-based inclusive *record* numbers (the header is record 1),
    which differ from physical line numbers only when a quoted field contains a
    line break. Cell contents are data: nothing that looks like a formula is
    evaluated.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from typing import ClassVar

from app.services.extraction.errors import InvalidDocumentError
from app.services.extraction.locators import SourceLocator, require_int
from app.services.extraction.model import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
)
from app.services.extraction.safety import decode_text_document
from app.services.extraction.tabular import (
    MAX_CELL_CHARACTERS,
    TableRow,
    batch_rows,
    build_header_labels,
    check_cell_length,
    check_table_limits,
    render_table_block,
    split_header_and_data,
)

TXT_MIME_TYPE = "text/plain"
CSV_MIME_TYPE = "text/csv"

TXT_EXTRACTOR_NAME = "txt-utf8-lines"
TXT_EXTRACTOR_VERSION = "1"
CSV_EXTRACTOR_NAME = "csv-header-rows"
CSV_EXTRACTOR_VERSION = "1"

TXT_SOFT_LINES = 60
TXT_SOFT_CHARACTERS = 6_000
TXT_HARD_LINES = 200
TXT_HARD_CHARACTERS = 16_000

_LINE_PATTERN = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z")


def _range_text(unit: str, start: int, end: int) -> str:
    return f"{unit} {start}" if start == end else f"{unit}s {start}\u2013{end}"


@dataclass(frozen=True)
class TextLineRangeLocator(SourceLocator):
    """Inclusive range of physical lines in a text file; ``line_start`` is 1-based."""

    kind: ClassVar[str] = "txt.lines"
    unit: ClassVar[str] = "lines"

    line_start: int
    line_end: int

    def __post_init__(self) -> None:
        require_int(self.line_start, "TextLineRangeLocator.line_start", minimum=1)
        require_int(self.line_end, "TextLineRangeLocator.line_end", minimum=self.line_start)

    def describe(self) -> str:
        return _range_text("line", self.line_start, self.line_end)


@dataclass(frozen=True)
class CsvRowRangeLocator(SourceLocator):
    """Inclusive range of CSV records; record 1 is the first record (normally the header)."""

    kind: ClassVar[str] = "csv.rows"
    unit: ClassVar[str] = "rows"

    row_start: int
    row_end: int

    def __post_init__(self) -> None:
        require_int(self.row_start, "CsvRowRangeLocator.row_start", minimum=1)
        require_int(self.row_end, "CsvRowRangeLocator.row_end", minimum=self.row_start)

    def describe(self) -> str:
        return _range_text("row", self.row_start, self.row_end)


def split_physical_lines(text: str) -> list[str]:
    """Lines with their terminators; ``"".join(result) == text``."""
    return _LINE_PATTERN.findall(text)


class TextDocumentExtractor:
    """``DocumentExtractor`` for UTF-8 plain text."""

    def __init__(self) -> None:
        self._identity = ExtractorIdentity(name=TXT_EXTRACTOR_NAME, version=TXT_EXTRACTOR_VERSION)

    @property
    def identity(self) -> ExtractorIdentity:
        return self._identity

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]:
        return frozenset({DocumentFormat.TXT})

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]:
        return frozenset({TextLineRangeLocator})

    def extract(self, data: bytes) -> NormalizedDocument:
        text = decode_text_document(data, label="text")
        lines = split_physical_lines(text)
        blocks: list[ExtractedBlock] = []
        if not lines:
            blocks.append(
                ExtractedBlock(index=0, text="", locator=TextLineRangeLocator(line_start=1, line_end=1))
            )
        current: list[str] = []
        current_chars = 0
        first_line = 1

        def flush(last_line: int) -> None:
            nonlocal current, current_chars, first_line
            blocks.append(
                ExtractedBlock(
                    index=len(blocks),
                    text="".join(current),
                    locator=TextLineRangeLocator(line_start=first_line, line_end=last_line),
                    content_type=BlockContentType.TEXT,
                )
            )
            current = []
            current_chars = 0
            first_line = last_line + 1

        for number, line in enumerate(lines, start=1):
            current.append(line)
            current_chars += len(line)
            is_blank = not line.strip()
            soft_reached = len(current) >= TXT_SOFT_LINES or current_chars >= TXT_SOFT_CHARACTERS
            hard_reached = len(current) >= TXT_HARD_LINES or current_chars >= TXT_HARD_CHARACTERS
            if (soft_reached and is_blank) or hard_reached:
                flush(number)
        if current:
            flush(len(lines))

        return NormalizedDocument(
            document_format=DocumentFormat.TXT,
            mime_type=TXT_MIME_TYPE,
            extractor=self._identity,
            blocks=tuple(blocks),
        )


def _sniff_dialect(text: str) -> type[csv.Dialect] | csv.Dialect:
    sample = text[:16_384]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        return csv.excel


class CsvDocumentExtractor:
    """``DocumentExtractor`` for delimited text with a header record."""

    def __init__(self) -> None:
        self._identity = ExtractorIdentity(name=CSV_EXTRACTOR_NAME, version=CSV_EXTRACTOR_VERSION)

    @property
    def identity(self) -> ExtractorIdentity:
        return self._identity

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]:
        return frozenset({DocumentFormat.CSV})

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]:
        return frozenset({CsvRowRangeLocator})

    def extract(self, data: bytes) -> NormalizedDocument:
        text = decode_text_document(data, label="CSV")
        dialect = _sniff_dialect(text)
        previous_limit = csv.field_size_limit()
        rows: list[TableRow] = []
        max_columns = 0
        cells = 0
        try:
            csv.field_size_limit(MAX_CELL_CHARACTERS + 1)
            reader = csv.reader(io.StringIO(text, newline=""), dialect)
            for record_number, record in enumerate(reader, start=1):
                for value in record:
                    check_cell_length(value, label="CSV file")
                max_columns = max(max_columns, len(record))
                cells += len(record)
                check_table_limits(
                    rows=record_number, columns=max_columns, cells=cells, label="CSV file"
                )
                rows.append(TableRow(row_number=record_number, values=tuple(record)))
        except csv.Error as exc:
            raise InvalidDocumentError(
                "The CSV file could not be parsed (malformed quoting or an oversized field)."
            ) from exc
        finally:
            csv.field_size_limit(previous_limit)

        header, data_rows = split_header_and_data(rows)
        if header is None:
            raise InvalidDocumentError("The CSV file contains no rows.")
        column_ref = str
        headers = build_header_labels(header, max_columns, column_ref)

        blocks: list[ExtractedBlock] = []
        batches = batch_rows(data_rows) or [[]]
        for batch in batches:
            start = batch[0].row_number if batch else header.row_number
            end = batch[-1].row_number if batch else header.row_number
            blocks.append(
                ExtractedBlock(
                    index=len(blocks),
                    text=render_table_block(headers=headers, column_ref=column_ref, rows=batch),
                    locator=CsvRowRangeLocator(row_start=start, row_end=end),
                    content_type=BlockContentType.TABLE,
                )
            )
        return NormalizedDocument(
            document_format=DocumentFormat.CSV,
            mime_type=CSV_MIME_TYPE,
            extractor=self._identity,
            blocks=tuple(blocks),
        )
