"""Deterministic header-preserving rendering of tabular rows into block text.

Rendering (version ``TABLE_RENDERING_VERSION``)::

    Sheet: Field Samples                     (optional context line)
    Columns: A = Sample ID | B = Site | C = pH
    Row 2 | Sample ID: A-01 | Site: North | pH: 7.2
    Row 3 | Sample ID: B-01 | Site: South | pH: [empty]

* Every value is paired with its column header so a retrieved row keeps its
  meaning on its own. The header row is repeated in every block.
* Truly empty cells render as ``[empty]``; textual markers such as ``N/A`` are
  data and are kept exactly as written.
* Line breaks inside a cell render as ``\\n`` and a literal ``|`` as ``\\|`` so
  one source row stays on one line.
* Row numbers are source row numbers, so blank source rows are omitted without
  renumbering anything.
* Duplicate or blank headers are disambiguated with the column reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.services.extraction.errors import InvalidDocumentError

TABLE_RENDERING_VERSION = "1"
EMPTY_CELL_MARKER = "[empty]"

MAX_TABLE_ROWS = 20_000
MAX_TABLE_COLUMNS = 200
MAX_TABLE_CELLS = 400_000
MAX_CELL_CHARACTERS = 5_000
ROWS_PER_BLOCK = 20


@dataclass(frozen=True, slots=True)
class TableRow:
    """One source row: its 1-based source row number and cell values by column."""

    row_number: int
    values: tuple[str | None, ...]

    @property
    def is_blank(self) -> bool:
        return all(value is None or value == "" for value in self.values)


def escape_cell(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r\n", "\\n")
        .replace("\r", "\\n")
        .replace("\n", "\\n")
    )


def check_table_limits(*, rows: int, columns: int, cells: int, label: str) -> None:
    if rows > MAX_TABLE_ROWS:
        raise InvalidDocumentError(
            f"The {label} exceeds the limit of {MAX_TABLE_ROWS:,} rows."
        )
    if columns > MAX_TABLE_COLUMNS:
        raise InvalidDocumentError(
            f"The {label} exceeds the limit of {MAX_TABLE_COLUMNS} columns."
        )
    if cells > MAX_TABLE_CELLS:
        raise InvalidDocumentError(
            f"The {label} exceeds the limit of {MAX_TABLE_CELLS:,} cells."
        )


def check_cell_length(value: str, *, label: str) -> None:
    if len(value) > MAX_CELL_CHARACTERS:
        raise InvalidDocumentError(
            f"A cell in the {label} exceeds the {MAX_CELL_CHARACTERS:,}-character limit."
        )


def build_header_labels(
    header: TableRow | None,
    column_count: int,
    column_ref,  # noqa: ANN001 - callable(int) -> str
) -> list[str]:
    """Header label per column (1-based positions), disambiguated and never blank."""
    raw: list[str] = []
    for position in range(1, column_count + 1):
        value = None
        if header is not None and position - 1 < len(header.values):
            value = header.values[position - 1]
        cleaned = " ".join(value.split()) if value else ""
        raw.append(cleaned or f"Column {column_ref(position)}")
    counts: dict[str, int] = {}
    for label in raw:
        counts[label] = counts.get(label, 0) + 1
    return [
        f"{label} [{column_ref(position)}]" if counts[label] > 1 else label
        for position, label in enumerate(raw, start=1)
    ]


def render_table_block(
    *,
    headers: Sequence[str],
    column_ref,  # noqa: ANN001 - callable(int) -> str
    rows: Sequence[TableRow],
    context_line: str | None = None,
) -> str:
    lines: list[str] = []
    if context_line:
        lines.append(context_line)
    lines.append(
        "Columns: "
        + " | ".join(
            f"{column_ref(position)} = {escape_cell(label)}"
            for position, label in enumerate(headers, start=1)
        )
    )
    for row in rows:
        parts = [f"Row {row.row_number}"]
        for position, label in enumerate(headers, start=1):
            value = row.values[position - 1] if position - 1 < len(row.values) else None
            rendered = EMPTY_CELL_MARKER if value is None or value == "" else escape_cell(value)
            parts.append(f"{escape_cell(label)}: {rendered}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def split_header_and_data(rows: Sequence[TableRow]) -> tuple[TableRow | None, list[TableRow]]:
    """First non-blank row is the header; remaining non-blank rows are data."""
    header: TableRow | None = None
    data: list[TableRow] = []
    for row in rows:
        if row.is_blank:
            continue
        if header is None:
            header = row
        else:
            data.append(row)
    return header, data


def batch_rows(rows: Sequence[TableRow], size: int = ROWS_PER_BLOCK) -> list[list[TableRow]]:
    return [list(rows[offset : offset + size]) for offset in range(0, len(rows), size)]
