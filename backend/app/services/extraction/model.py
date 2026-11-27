"""Format-independent normalized document representation.

An extractor turns the bytes of one document into a ``NormalizedDocument``: an
ordered tuple of ``ExtractedBlock`` values, each pairing verbatim source text
with a ``SourceLocator`` that says where in the original document it came from.
Downstream code (chunking, retrieval, citation) can then work with any format
without knowing the format, and every piece of text keeps its provenance.

Conventions
-----------
* ``ExtractedBlock.index`` is **0-based**, contiguous and in document order. It
  identifies a block within its document and is deterministic for the same
  bytes and extractor version.
* Locator coordinates use the convention documented on each locator type.
  ``PdfPageLocator.page_number`` is **1-based**, matching PDF viewers and the
  existing API (``page_number``).
* A structural unit with no text is still a block, with ``text == ""``.
  Emptiness is information (a blank or scanned page), never a reason to omit.

What is source text and what is not
-----------------------------------
``ExtractedBlock.text`` is the text exactly as the extractor read it: never
stripped, re-wrapped, prefixed or annotated. Everything else is separate:
``locator`` (position), ``section`` (context), ``content_type`` (kind of
content) and the document-level format/MIME/extractor fields (metadata).
Citations such as "page 3" come from ``locator.describe()`` and must be added by
the code that presents a block, not stored in ``text``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.services.extraction.locators import SourceLocator

_MIME_TYPE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*$")
_EXTRACTOR_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class DocumentFormat(str, Enum):
    """Document formats the platform has a normalized representation for.

    A member exists only once an extractor for it exists. Formats are identified
    by the caller (upload validation or a stored record), never inferred by an
    extractor from a file name.
    """

    PDF = "pdf"
    TXT = "txt"
    CSV = "csv"
    DOCX = "docx"
    XLSX = "xlsx"


class BlockContentType(str, Enum):
    """Kind of content a block holds.

    ``TEXT`` is prose read verbatim from the source. ``TABLE`` is a
    deterministic, versioned rendering of tabular rows in which every value is
    paired with its column header (see ``app.services.extraction.tabular``);
    its text is not a byte-for-byte copy of the source file.
    """

    TEXT = "text"
    TABLE = "table"


@dataclass(frozen=True, slots=True)
class ExtractorIdentity:
    """Which extractor implementation produced a result, for reproducibility.

    ``name`` is a stable identifier of the extraction strategy. ``version``
    belongs to that strategy as implemented by EvidenceDesk and must change
    whenever the normalized output for the same input bytes could change.
    ``engine`` / ``engine_version`` record the third-party parser actually used
    at run time, when there is one, as reported by its installed package.
    """

    name: str
    version: str
    engine: str | None = None
    engine_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _EXTRACTOR_NAME_PATTERN.match(self.name):
            raise ValueError(
                "ExtractorIdentity.name must be lowercase letters, digits, '.', "
                "'_' or '-', starting with a letter or digit."
            )
        if not isinstance(self.version, str) or not self.version or self.version != self.version.strip():
            raise ValueError("ExtractorIdentity.version must be a non-empty string.")
        for label, value in (("engine", self.engine), ("engine_version", self.engine_version)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"ExtractorIdentity.{label} must be None or a non-empty string.")
        if self.engine_version is not None and self.engine is None:
            raise ValueError("ExtractorIdentity.engine_version requires engine.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "engine": self.engine,
            "engine_version": self.engine_version,
        }


@dataclass(frozen=True, slots=True)
class SectionInfo:
    """Where a block sits in the document's own heading structure (context).

    ``heading_path`` runs from the outermost heading to the innermost, e.g.
    ``("4. Payment", "4.2 Late fees")``. It describes the block; it is never
    part of its text. Extractors set it only when the format supplies real
    structure, and leave ``ExtractedBlock.section`` as ``None`` otherwise.
    """

    heading_path: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.heading_path, tuple) or not self.heading_path:
            raise ValueError("SectionInfo.heading_path must be a non-empty tuple.")
        for heading in self.heading_path:
            if not isinstance(heading, str) or not heading.strip():
                raise ValueError("SectionInfo headings must be non-blank strings.")

    def to_dict(self) -> dict[str, Any]:
        return {"heading_path": list(self.heading_path)}


@dataclass(frozen=True, slots=True)
class ExtractedBlock:
    """One block of text from a document: verbatim text plus its provenance.

    A block lies within one structural unit (a page, a sheet, a slide...) named by
    its locator. It may be that unit's entire text, as with the native PDF
    extractor's one-block-per-page output, or only part of it, so several blocks
    can share a unit and an equal locator. ``index`` orders blocks within the
    document; it is not a structural coordinate and never replaces the locator.
    """

    index: int
    text: str
    locator: SourceLocator
    content_type: BlockContentType = BlockContentType.TEXT
    section: SectionInfo | None = None

    def __post_init__(self) -> None:
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("ExtractedBlock.index must be an int >= 0.")
        if not isinstance(self.text, str):
            raise TypeError("ExtractedBlock.text must be a str (use '' for an empty unit).")
        if not isinstance(self.locator, SourceLocator):
            raise TypeError("ExtractedBlock.locator must be a SourceLocator.")
        if not isinstance(self.content_type, BlockContentType):
            raise TypeError("ExtractedBlock.content_type must be a BlockContentType.")
        if self.section is not None and not isinstance(self.section, SectionInfo):
            raise TypeError("ExtractedBlock.section must be a SectionInfo or None.")

    @property
    def unit(self) -> str:
        """Structural unit of the source (``"page"``...), defined by the locator."""
        return self.locator.unit

    @property
    def has_text(self) -> bool:
        """True when the text contains anything other than whitespace."""
        return bool(self.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "unit": self.unit,
            "locator": self.locator.to_dict(),
            "content_type": self.content_type.value,
            "section": None if self.section is None else self.section.to_dict(),
            "has_text": self.has_text,
            "text": self.text,
        }


@dataclass(frozen=True, slots=True)
class NormalizedDocument:
    """The normalized extraction of one document.

    ``blocks`` may be any iterable of blocks; it is stored as a tuple. Block
    indexes must be exactly ``0 .. len(blocks) - 1`` in order.
    """

    document_format: DocumentFormat
    mime_type: str
    extractor: ExtractorIdentity
    blocks: tuple[ExtractedBlock, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.document_format, DocumentFormat):
            raise TypeError("NormalizedDocument.document_format must be a DocumentFormat.")
        if not isinstance(self.mime_type, str) or not _MIME_TYPE_PATTERN.match(self.mime_type):
            raise ValueError(
                "NormalizedDocument.mime_type must be a lowercase 'type/subtype' "
                "media type without parameters."
            )
        if not isinstance(self.extractor, ExtractorIdentity):
            raise TypeError("NormalizedDocument.extractor must be an ExtractorIdentity.")
        blocks = _as_block_tuple(self.blocks)
        for position, block in enumerate(blocks):
            if block.index != position:
                raise ValueError(
                    f"Block indexes must be 0..n-1 in document order; the block at "
                    f"position {position} has index {block.index}."
                )
        object.__setattr__(self, "blocks", blocks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_format": self.document_format.value,
            "mime_type": self.mime_type,
            "extractor": self.extractor.to_dict(),
            "blocks": [block.to_dict() for block in self.blocks],
        }


def _as_block_tuple(blocks: Iterable[ExtractedBlock]) -> tuple[ExtractedBlock, ...]:
    if isinstance(blocks, (str, bytes)):
        raise TypeError("NormalizedDocument.blocks must be an iterable of ExtractedBlock.")
    try:
        result = tuple(blocks)
    except TypeError:
        raise TypeError("NormalizedDocument.blocks must be an iterable of ExtractedBlock.") from None
    for block in result:
        if not isinstance(block, ExtractedBlock):
            raise TypeError("NormalizedDocument.blocks must contain only ExtractedBlock values.")
    return result
