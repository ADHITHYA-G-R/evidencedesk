"""Normalized extraction model and source locators.

Everything here is pure Python: no PDF parsing, database, FastAPI or storage.
"""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, dataclass
from typing import ClassVar

import pytest

from app.services.extraction import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
    PdfPageLocator,
    SectionInfo,
    SourceLocator,
)
from app.services.extraction.locators import require_int

IDENTITY = ExtractorIdentity(name="unit-test-extractor", version="1")


def _block(index: int = 0, text: str = "text", page: int = 1) -> ExtractedBlock:
    return ExtractedBlock(index=index, text=text, locator=PdfPageLocator(page_number=page))


def _document(blocks, **overrides) -> NormalizedDocument:
    values = {
        "document_format": DocumentFormat.PDF,
        "mime_type": "application/pdf",
        "extractor": IDENTITY,
        "blocks": blocks,
    }
    values.update(overrides)
    return NormalizedDocument(**values)


# --------------------------------------------------------------------------
# Locators
# --------------------------------------------------------------------------


def test_pdf_page_locator_is_one_based_and_describes_itself() -> None:
    locator = PdfPageLocator(page_number=1)

    assert locator.page_number == 1
    assert locator.kind == "pdf.page"
    assert locator.unit == "page"
    assert locator.describe() == "page 1"
    assert locator.to_dict() == {"kind": "pdf.page", "page_number": 1}


@pytest.mark.parametrize("invalid", [0, -1, -100])
def test_pdf_page_locator_rejects_page_numbers_below_one(invalid: int) -> None:
    with pytest.raises(ValueError, match="page_number"):
        PdfPageLocator(page_number=invalid)


@pytest.mark.parametrize("invalid", [True, False, "1", 1.0, None])
def test_pdf_page_locator_requires_a_real_int(invalid: object) -> None:
    with pytest.raises(TypeError, match="page_number"):
        PdfPageLocator(page_number=invalid)  # type: ignore[arg-type]


def test_locators_are_immutable_comparable_and_hashable() -> None:
    first, same, other = PdfPageLocator(2), PdfPageLocator(2), PdfPageLocator(3)

    assert first == same and first != other
    assert len({first, same, other}) == 2
    with pytest.raises(FrozenInstanceError):
        first.page_number = 9  # type: ignore[misc]


def test_base_locator_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        SourceLocator()


@pytest.mark.parametrize(
    ("kind", "unit"),
    [
        ("page", "page"),  # kind must be '<format>.<unit>'
        ("PDF.page", "page"),  # lowercase only
        ("pdf.page", "Page"),  # unit must be a lowercase identifier
        ("pdf.sheet", "page"),  # kind must end with its unit
    ],
)
def test_locator_subclasses_must_declare_a_well_formed_kind_and_unit(
    kind: str, unit: str
) -> None:
    with pytest.raises(TypeError):
        type("_Bad", (SourceLocator,), {"kind": kind, "unit": unit})


def test_well_formed_kind_and_unit_are_accepted() -> None:
    locator_type = type("_Good", (SourceLocator,), {"kind": "testfmt.cell", "unit": "cell"})
    assert locator_type.kind == "testfmt.cell"


def test_locator_subclass_without_kind_is_rejected() -> None:
    with pytest.raises(TypeError, match="kind"):

        @dataclass(frozen=True)
        class _NoKind(SourceLocator):  # noqa: F841
            unit: ClassVar[str] = "page"


def test_require_int_helper_validates_coordinates() -> None:
    assert require_int(5, "x", minimum=0) == 5
    with pytest.raises(ValueError):
        require_int(-1, "x", minimum=0)
    with pytest.raises(TypeError):
        require_int(True, "x", minimum=0)


def test_new_locator_types_can_be_added_without_touching_existing_code() -> None:
    """A future format defines its own locator; blocks and documents accept it."""

    @dataclass(frozen=True)
    class RangeLocator(SourceLocator):
        kind: ClassVar[str] = "testfmt.range"
        unit: ClassVar[str] = "range"

        container: str
        first_row: int
        last_row: int

        def __post_init__(self) -> None:
            require_int(self.first_row, "first_row", minimum=1)
            require_int(self.last_row, "last_row", minimum=self.first_row)

        def describe(self) -> str:
            return f"{self.container}!{self.first_row}:{self.last_row}"

    block = ExtractedBlock(
        index=0, text="a,b", locator=RangeLocator("Sheet1", 1, 4)
    )
    document = _document([block])

    assert block.unit == "range"
    assert block.locator.describe() == "Sheet1!1:4"
    assert document.to_dict()["blocks"][0]["locator"] == {
        "kind": "testfmt.range",
        "container": "Sheet1",
        "first_row": 1,
        "last_row": 4,
    }
    assert RangeLocator("Sheet1", 1, 4) != PdfPageLocator(1)
    with pytest.raises(ValueError):
        RangeLocator("Sheet1", 5, 4)


# --------------------------------------------------------------------------
# Blocks
# --------------------------------------------------------------------------


def test_block_exposes_position_text_unit_and_defaults() -> None:
    block = _block(index=3, text="Hello", page=4)

    assert block.index == 3
    assert block.text == "Hello"
    assert block.locator == PdfPageLocator(4)
    assert block.unit == "page"
    assert block.content_type is BlockContentType.TEXT
    assert block.section is None
    assert block.has_text is True


def test_empty_and_whitespace_only_blocks_are_valid_and_report_no_text() -> None:
    assert _block(text="").has_text is False
    assert _block(text=" \n\t ").has_text is False
    assert _block(text="").text == ""


@pytest.mark.parametrize(
    "text",
    [
        "  leading and trailing  ",
        "line one\r\nline two\r\n",
        "tabs\tand\u00a0no-break\u2003em-space",
        "caf\u00e9 \u4e2d\u6587 \U0001f600",
        "trailing newline\n",
        "\n\nonly leading newlines",
    ],
)
def test_block_text_is_stored_verbatim(text: str) -> None:
    block = _block(text=text)

    assert block.text == text
    assert block.to_dict()["text"] == text


def test_block_text_is_separate_from_locator_and_context() -> None:
    block = ExtractedBlock(
        index=0,
        text="Payment is due within 30 days.",
        locator=PdfPageLocator(7),
        section=SectionInfo(("4. Payment", "4.1 Terms")),
    )
    data = block.to_dict()

    assert data["text"] == "Payment is due within 30 days."
    assert "page" not in block.text and "Payment" in block.text
    assert data["locator"] == {"kind": "pdf.page", "page_number": 7}
    assert data["section"] == {"heading_path": ["4. Payment", "4.1 Terms"]}


@pytest.mark.parametrize("index", [-1, True, "0", 0.0, None])
def test_block_index_must_be_a_non_negative_int(index: object) -> None:
    with pytest.raises(ValueError, match="index"):
        ExtractedBlock(index=index, text="x", locator=PdfPageLocator(1))  # type: ignore[arg-type]


@pytest.mark.parametrize("text", [None, b"bytes", 5, ["x"]])
def test_block_text_must_be_a_string(text: object) -> None:
    with pytest.raises(TypeError, match="text"):
        ExtractedBlock(index=0, text=text, locator=PdfPageLocator(1))  # type: ignore[arg-type]


def test_block_rejects_wrong_locator_content_type_and_section_types() -> None:
    with pytest.raises(TypeError, match="locator"):
        ExtractedBlock(index=0, text="x", locator={"page": 1})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="content_type"):
        ExtractedBlock(index=0, text="x", locator=PdfPageLocator(1), content_type="text")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="section"):
        ExtractedBlock(index=0, text="x", locator=PdfPageLocator(1), section=("a",))  # type: ignore[arg-type]


def test_blocks_are_immutable() -> None:
    block = _block()
    with pytest.raises(FrozenInstanceError):
        block.text = "changed"  # type: ignore[misc]


def test_section_info_validation() -> None:
    assert SectionInfo(("A",)).heading_path == ("A",)
    for invalid in [(), ["A"], ("A", ""), ("  ",), ("A", None)]:
        with pytest.raises(ValueError):
            SectionInfo(invalid)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Extractor identity
# --------------------------------------------------------------------------


def test_extractor_identity_accepts_valid_values_and_serializes() -> None:
    identity = ExtractorIdentity("pdf-native-text", "1", "PyMuPDF", "2.1")

    assert identity.to_dict() == {
        "name": "pdf-native-text",
        "version": "1",
        "engine": "PyMuPDF",
        "engine_version": "2.1",
    }
    assert ExtractorIdentity("x", "1").engine is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "Upper", "version": "1"},
        {"name": "", "version": "1"},
        {"name": "has space", "version": "1"},
        {"name": "ok", "version": ""},
        {"name": "ok", "version": " 1"},
        {"name": "ok", "version": "1", "engine": ""},
        {"name": "ok", "version": "1", "engine_version": "2.0"},  # needs engine
    ],
)
def test_extractor_identity_rejects_invalid_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ExtractorIdentity(**kwargs)


# --------------------------------------------------------------------------
# Documents
# --------------------------------------------------------------------------


def test_document_keeps_blocks_in_order_as_an_immutable_tuple() -> None:
    blocks = [_block(0, "a", 1), _block(1, "b", 2), _block(2, "c", 3)]
    document = _document(blocks)

    assert document.blocks == tuple(blocks)
    assert isinstance(document.blocks, tuple)
    blocks.append(_block(3, "d", 4))  # later mutation of the source list is not visible
    assert len(document.blocks) == 3
    with pytest.raises(FrozenInstanceError):
        document.blocks = ()  # type: ignore[misc]


def test_document_with_no_blocks_is_valid() -> None:
    assert _document([]).blocks == ()


@pytest.mark.parametrize(
    "indexes",
    [[1, 2], [0, 2], [0, 0], [1, 0], [0, 1, 1], [2, 1, 0]],
    ids=["starts-at-1", "gap", "duplicate", "swapped", "repeat", "reversed"],
)
def test_document_requires_contiguous_zero_based_indexes_in_order(indexes: list[int]) -> None:
    blocks = [_block(index, f"t{index}", page=position + 1) for position, index in enumerate(indexes)]

    with pytest.raises(ValueError, match="indexes"):
        _document(blocks)


@pytest.mark.parametrize(
    "mime_type",
    ["", "pdf", "PDF/PDF", "application/pdf; charset=utf-8", "application/", "/pdf", None],
)
def test_document_requires_a_bare_lowercase_media_type(mime_type: object) -> None:
    with pytest.raises(ValueError, match="mime_type"):
        _document([], mime_type=mime_type)


def test_document_rejects_wrong_field_types() -> None:
    with pytest.raises(TypeError, match="document_format"):
        _document([], document_format="pdf")
    with pytest.raises(TypeError, match="extractor"):
        _document([], extractor="pdf-native-text")
    with pytest.raises(TypeError, match="blocks"):
        _document(["not a block"])
    with pytest.raises(TypeError, match="blocks"):
        _document("abc")
    with pytest.raises(TypeError, match="blocks"):
        _document(5)


def test_equal_inputs_produce_equal_documents_and_serialization_is_deterministic() -> None:
    def build() -> NormalizedDocument:
        return _document([_block(0, "a", 1), _block(1, "", 2)])

    assert build() == build()
    assert json.dumps(build().to_dict()) == json.dumps(build().to_dict())


def test_document_serialization_is_json_compatible_and_complete() -> None:
    document = _document([_block(0, "a", 1), _block(1, "", 2)])
    data = json.loads(json.dumps(document.to_dict()))

    assert set(data) == {"document_format", "mime_type", "extractor", "blocks"}
    assert data["document_format"] == "pdf"
    assert [block["index"] for block in data["blocks"]] == [0, 1]
    assert [block["has_text"] for block in data["blocks"]] == [True, False]
    assert set(data["blocks"][0]) == {
        "index", "unit", "locator", "content_type", "section", "has_text", "text",
    }
