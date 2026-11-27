"""Extractor registry: registration, snapshot contract, resolution, result checks.

Uses fake extractors, so no PDF parsing, database, FastAPI or storage is involved.
``DocumentFormat`` currently has a single member, so every fake claims PDF; this
means behaviour that needs two formats at once (for example multi-format
registration atomicity) cannot be exercised meaningfully yet and is not claimed
here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import pytest

from app.services.extraction import (
    ConflictingLocatorKindError,
    DocumentExtractionError,
    DocumentFormat,
    DuplicateExtractorError,
    ExtractedBlock,
    ExtractorContractError,
    ExtractorIdentity,
    ExtractorRegistry,
    ExtractorRegistryError,
    InvalidDocumentError,
    InvalidExtractorError,
    InvalidLocatorTypeError,
    NormalizedDocument,
    PdfDocumentExtractor,
    PdfPageLocator,
    SourceLocator,
    UnsupportedFormatError,
    create_default_registry,
)
from app.services.extraction.locators import require_int

PDF_ONLY = frozenset({DocumentFormat.PDF})
PAGE_LOCATOR_ONLY = frozenset({PdfPageLocator})


@dataclass(frozen=True)
class CellLocator(SourceLocator):
    kind: ClassVar[str] = "testfmt.cell"
    unit: ClassVar[str] = "cell"

    row: int

    def __post_init__(self) -> None:
        require_int(self.row, "row", minimum=1)

    def describe(self) -> str:
        return f"row {self.row}"


def _make_locator_class(kind: str, unit: str):  # noqa: ANN202
    """A new, distinct locator class on every call (same name, same kind)."""
    return dataclass(frozen=True)(type("_Locator", (SourceLocator,), {"kind": kind, "unit": unit}))


class FakeExtractor:
    """Conforming extractor whose declarations are plain, changeable attributes."""

    def __init__(
        self,
        name: str = "fake-pdf",
        formats: object = PDF_ONLY,
        *,
        locator_types: object = PAGE_LOCATOR_ONLY,
        error: Exception | None = None,
        result: object = None,
        locator: SourceLocator | None = None,
    ) -> None:
        self._identity: object = ExtractorIdentity(name=name, version="1")
        self._formats = formats
        self._locator_types = locator_types
        self._error = error
        self._result = result
        self._locator = locator or PdfPageLocator(1)
        self.received: list[bytes] = []

    @property
    def identity(self):  # type: ignore[no-untyped-def]
        return self._identity

    @property
    def supported_formats(self):  # type: ignore[no-untyped-def]
        return self._formats

    @property
    def locator_types(self):  # type: ignore[no-untyped-def]
        return self._locator_types

    def extract(self, data: bytes) -> NormalizedDocument:
        self.received.append(data)
        if self._error is not None:
            raise self._error
        if self._result is not None:
            return self._result  # type: ignore[return-value]
        return NormalizedDocument(
            document_format=DocumentFormat.PDF,
            mime_type="application/pdf",
            extractor=self._identity,  # type: ignore[arg-type]
            blocks=(ExtractedBlock(0, "fake", self._locator),),
        )


def _registered(extractor: FakeExtractor | None = None) -> tuple[ExtractorRegistry, FakeExtractor]:
    registry = ExtractorRegistry()
    extractor = extractor or FakeExtractor("alpha")
    registry.register(extractor)
    return registry, extractor


def _assert_empty(registry: ExtractorRegistry) -> None:
    assert registry.supported_formats() == ()
    assert registry.locator_kinds() == ()
    assert registry.supports(DocumentFormat.PDF) is False


# --------------------------------------------------------------------------
# Default registry
# --------------------------------------------------------------------------


def test_default_registry_contains_exactly_the_implemented_extractors() -> None:
    registry = create_default_registry()

    assert set(registry.supported_formats()) == {
        DocumentFormat.PDF,
        DocumentFormat.TXT,
        DocumentFormat.CSV,
        DocumentFormat.DOCX,
        DocumentFormat.XLSX,
    }
    assert registry.locator_kinds() == (
        "csv.rows",
        "docx.paragraphs",
        "docx.table_rows",
        "pdf.page",
        "txt.lines",
        "xlsx.rows",
    )
    assert isinstance(registry.resolve(DocumentFormat.PDF), PdfDocumentExtractor)
    assert registry.resolve("pdf") is registry.resolve(DocumentFormat.PDF)
    assert registry.supports(DocumentFormat.PDF) and registry.supports("pdf")


def test_default_registry_is_a_fresh_instance_each_time() -> None:
    first, second = create_default_registry(), create_default_registry()

    assert first is not second
    assert first.resolve("pdf") is not second.resolve("pdf")


def test_default_registry_does_not_claim_other_formats() -> None:
    registry = create_default_registry()

    for claimed in ["pptx", "doc", "xls", "xlsm", "eml", "msg", "png", "image", "jpeg"]:
        assert registry.supports(claimed) is False
        with pytest.raises(UnsupportedFormatError):
            registry.resolve(claimed)


# --------------------------------------------------------------------------
# Resolution
# --------------------------------------------------------------------------


def test_empty_registry_resolves_nothing() -> None:
    registry = ExtractorRegistry()

    _assert_empty(registry)
    with pytest.raises(UnsupportedFormatError, match="No extractor is registered"):
        registry.resolve(DocumentFormat.PDF)


@pytest.mark.parametrize(
    "value",
    ["pptx", "PDF", "Pdf", "", " pdf", ".pdf", "application/pdf", "report.pdf", None, 5, b"pdf"],
)
def test_unrecognized_format_values_are_unsupported_not_guessed(value: object) -> None:
    registry, _ = _registered()

    assert registry.supports(value) is False  # type: ignore[arg-type]
    with pytest.raises(UnsupportedFormatError, match="not a recognized document format"):
        registry.resolve(value)  # type: ignore[arg-type]


def test_resolution_is_deterministic_and_does_not_depend_on_content() -> None:
    registry, extractor = _registered()

    results = {id(registry.resolve("pdf")) for _ in range(5)}
    results |= {id(registry.resolve(DocumentFormat.PDF)) for _ in range(5)}

    assert results == {id(extractor)}
    assert extractor.received == []  # resolving never touches document bytes


# --------------------------------------------------------------------------
# Registration: duplicates
# --------------------------------------------------------------------------


def test_second_extractor_for_the_same_format_is_rejected_and_nothing_changes() -> None:
    registry, first = _registered(FakeExtractor("first"))

    with pytest.raises(DuplicateExtractorError, match="already handled by extractor 'first'"):
        registry.register(FakeExtractor("second"))

    assert registry.resolve(DocumentFormat.PDF) is first  # no "last wins"
    assert registry.supported_formats() == (DocumentFormat.PDF,)


def test_rejected_registration_records_no_formats_names_or_locator_kinds() -> None:
    """A registration that fails a duplicate check changes nothing observable.

    The rejected extractor declares a locator class the registry has not seen; if
    any state were recorded before the failure, its kind would show up. (Whether a
    *multi-format* registration is atomic cannot be shown until a second
    ``DocumentFormat`` exists.)
    """
    registry, first = _registered(FakeExtractor("first"))
    kinds_before = registry.locator_kinds()
    rejected = FakeExtractor(
        "second", locator_types=frozenset({PdfPageLocator, CellLocator})
    )

    with pytest.raises(DuplicateExtractorError):
        registry.register(rejected)

    assert registry.locator_kinds() == kinds_before == ("pdf.page",)
    assert registry.supported_formats() == (DocumentFormat.PDF,)
    assert registry.resolve("pdf") is first


def test_registering_the_same_extractor_twice_is_rejected() -> None:
    registry, extractor = _registered(FakeExtractor("same"))

    with pytest.raises(DuplicateExtractorError, match="already registered"):
        registry.register(extractor)


def test_conflicting_registrations_fail_the_same_way_in_either_order() -> None:
    for order in [("a", "b"), ("b", "a")]:
        registry = ExtractorRegistry()
        registry.register(FakeExtractor(order[0]))
        with pytest.raises(DuplicateExtractorError):
            registry.register(FakeExtractor(order[1]))
        assert registry.resolve("pdf").identity.name == order[0]


# --------------------------------------------------------------------------
# Registration: validation happens before any state changes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extractor",
    [
        object(),
        "pdf",
        None,
        type(
            "NoExtract",
            (),
            {
                "identity": ExtractorIdentity("x", "1"),
                "supported_formats": PDF_ONLY,
                "locator_types": PAGE_LOCATOR_ONLY,
            },
        )(),
        type(
            "NoLocatorTypes",
            (),
            {
                "identity": ExtractorIdentity("x", "1"),
                "supported_formats": PDF_ONLY,
                "extract": lambda self, data: None,
            },
        )(),
    ],
    ids=["object", "str", "None", "missing-extract", "missing-locator_types"],
)
def test_objects_that_do_not_satisfy_the_contract_are_rejected(extractor: object) -> None:
    registry = ExtractorRegistry()

    with pytest.raises(InvalidExtractorError):
        registry.register(extractor)  # type: ignore[arg-type]

    _assert_empty(registry)


@pytest.mark.parametrize(
    "identity",
    ["not-an-identity", None, 5, {"name": "x", "version": "1"}, ("x", "1")],
    ids=["str", "None", "int", "dict", "tuple"],
)
def test_malformed_identity_is_a_registration_error_not_an_attribute_error(
    identity: object,
) -> None:
    registry = ExtractorRegistry()
    extractor = FakeExtractor()
    extractor._identity = identity

    with pytest.raises(InvalidExtractorError, match="ExtractorIdentity"):
        registry.register(extractor)

    _assert_empty(registry)


@pytest.mark.parametrize("attribute", ["identity", "supported_formats", "locator_types"])
def test_a_declaration_that_cannot_be_read_is_a_registration_error(attribute: str) -> None:
    class Broken(FakeExtractor):
        pass

    def explode(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("secret detail")

    setattr(Broken, attribute, property(explode))
    registry = ExtractorRegistry()

    with pytest.raises(InvalidExtractorError, match="could not be read") as excinfo:
        registry.register(Broken())

    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert "secret" not in str(excinfo.value)
    _assert_empty(registry)


@pytest.mark.parametrize(
    "formats",
    [frozenset(), {DocumentFormat.PDF}, [DocumentFormat.PDF], frozenset({"pdf"}), None],
    ids=["empty", "plain-set", "list", "str-member", "None"],
)
def test_supported_formats_must_be_a_non_empty_frozenset_of_document_formats(
    formats: object,
) -> None:
    registry = ExtractorRegistry()

    with pytest.raises(InvalidExtractorError, match="non-empty frozenset of DocumentFormat"):
        registry.register(FakeExtractor(formats=formats))

    _assert_empty(registry)


@pytest.mark.parametrize(
    "locator_types",
    [
        frozenset(),
        {PdfPageLocator},
        [PdfPageLocator],
        None,
        frozenset({"pdf.page"}),
        frozenset({PdfPageLocator(1)}),
        frozenset({int}),
    ],
    ids=["empty", "plain-set", "list", "None", "str-member", "instance-member", "non-locator-class"],
)
def test_locator_types_must_be_a_non_empty_frozenset_of_locator_classes(
    locator_types: object,
) -> None:
    registry = ExtractorRegistry()

    with pytest.raises(InvalidExtractorError, match="locator_types"):
        registry.register(FakeExtractor(locator_types=locator_types))

    _assert_empty(registry)


def test_the_abstract_base_locator_cannot_be_registered() -> None:
    registry = ExtractorRegistry()

    with pytest.raises(InvalidLocatorTypeError, match="abstract"):
        registry.register(FakeExtractor(locator_types=frozenset({SourceLocator})))

    _assert_empty(registry)


def test_conflicting_locator_kinds_in_one_registration_reject_it_atomically() -> None:
    first = _make_locator_class("testfmt.cell", "cell")
    second = _make_locator_class("testfmt.cell", "cell")
    registry = ExtractorRegistry()

    with pytest.raises(ConflictingLocatorKindError, match="testfmt.cell"):
        registry.register(
            FakeExtractor(locator_types=frozenset({PdfPageLocator, first, second}))
        )

    _assert_empty(registry)  # not even the valid PdfPageLocator was recorded


# --------------------------------------------------------------------------
# The registered contract is an immutable snapshot
# --------------------------------------------------------------------------


def test_registration_reads_each_declaration_once_and_keeps_a_copy() -> None:
    reads: list[str] = []

    class Counting(FakeExtractor):
        @property
        def identity(self):  # type: ignore[no-untyped-def]
            reads.append("identity")
            return ExtractorIdentity("counting", str(len(reads)))

    registry = ExtractorRegistry()
    registry.register(Counting())

    assert reads == ["identity"]  # one snapshot read; later checks use the copy


def test_changing_identity_after_registration_does_not_change_the_registered_contract() -> None:
    registry, extractor = _registered(FakeExtractor("alpha"))
    extractor._identity = ExtractorIdentity("beta", "9")

    # Records keep using the registered name, not the live one.
    with pytest.raises(DuplicateExtractorError, match="named 'alpha' is already registered"):
        registry.register(FakeExtractor("alpha"))
    with pytest.raises(DuplicateExtractorError, match="already handled by extractor 'alpha'"):
        registry.register(FakeExtractor("beta"))
    assert registry.supports("pdf") and registry.resolve("pdf") is extractor

    # And a drifted extractor is not run, with its result unreachable.
    with pytest.raises(ExtractorContractError, match="'alpha' changed its identity"):
        registry.extract("pdf", b"data")
    assert extractor.received == []


def test_changing_supported_formats_after_registration_does_not_change_resolution() -> None:
    registry, extractor = _registered()
    extractor._formats = frozenset()

    assert registry.supports("pdf") is True
    assert registry.resolve("pdf") is extractor
    assert registry.supported_formats() == (DocumentFormat.PDF,)
    with pytest.raises(ExtractorContractError, match="changed its identity, supported formats"):
        registry.extract("pdf", b"data")
    assert extractor.received == []


def test_changing_locator_types_after_registration_is_rejected_at_extraction() -> None:
    registry, extractor = _registered()
    extractor._locator_types = frozenset({PdfPageLocator, CellLocator})

    assert registry.locator_kinds() == ("pdf.page",)  # catalog unaffected
    with pytest.raises(ExtractorContractError, match="locator types"):
        registry.extract("pdf", b"data")
    assert extractor.received == []


def test_a_declaration_that_becomes_unreadable_is_a_contract_error_not_a_crash() -> None:
    class Fragile(FakeExtractor):
        broken = False

        @property
        def identity(self):  # type: ignore[no-untyped-def]
            if self.broken:
                raise RuntimeError("secret detail")
            return self._identity

    extractor = Fragile("fragile")
    registry, _ = _registered(extractor)
    extractor.broken = True

    with pytest.raises(ExtractorContractError, match="no longer exposes") as excinfo:
        registry.extract("pdf", b"data")

    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert "secret" not in str(excinfo.value)
    assert extractor.received == []


def test_an_extractor_whose_identity_changes_on_every_read_is_caught_at_extraction() -> None:
    class Flapping(FakeExtractor):
        reads = 0

        @property
        def identity(self):  # type: ignore[no-untyped-def]
            type(self).reads += 1
            return ExtractorIdentity("flapping", str(type(self).reads))

    registry = ExtractorRegistry()
    registry.register(Flapping())  # snapshot is version "1"

    with pytest.raises(ExtractorContractError, match="changed its identity"):
        registry.extract("pdf", b"x")
    assert registry.supports("pdf")  # still registered under the snapshot


def test_result_is_validated_against_the_registered_identity_not_the_live_one() -> None:
    """Drift that happens *during* extraction cannot launder a different identity."""
    registry, extractor = _registered(FakeExtractor("alpha"))
    original_extract = extractor.extract

    def drifting_extract(data: bytes) -> NormalizedDocument:
        extractor._identity = ExtractorIdentity("alpha", "2")  # changes mid-run
        return original_extract(data)  # stamped with the new, unregistered identity

    extractor.extract = drifting_extract  # type: ignore[method-assign]

    with pytest.raises(ExtractorContractError, match="different extractor identity"):
        registry.extract("pdf", b"x")


def test_unchanged_extractor_passes_the_drift_check_repeatedly() -> None:
    registry, extractor = _registered()

    registry.extract("pdf", b"one")
    registry.extract("pdf", b"two")

    assert extractor.received == [b"one", b"two"]


# --------------------------------------------------------------------------
# registry.extract
# --------------------------------------------------------------------------


def test_extract_delegates_bytes_unchanged_and_returns_the_extractor_result() -> None:
    registry, extractor = _registered()
    payload = b"%PDF-fake \x00\xff payload"

    document = registry.extract("pdf", payload)

    assert extractor.received == [payload]
    assert document.blocks[0].text == "fake"


def test_extract_for_an_unsupported_format_fails_before_touching_any_extractor() -> None:
    registry, extractor = _registered()

    with pytest.raises(UnsupportedFormatError):
        registry.extract("docx", b"data")

    assert extractor.received == []


def test_document_errors_propagate_unchanged_through_the_registry() -> None:
    cause = ValueError("parser detail")
    failure = InvalidDocumentError("The file is corrupt.")
    failure.__cause__ = cause
    registry, _ = _registered(FakeExtractor(error=failure))

    with pytest.raises(InvalidDocumentError, match="The file is corrupt.") as excinfo:
        registry.extract("pdf", b"x")

    assert excinfo.value is failure
    assert excinfo.value.__cause__ is cause


def test_unexpected_exceptions_from_an_extractor_are_not_swallowed() -> None:
    registry, _ = _registered(FakeExtractor(error=RuntimeError("bug")))

    with pytest.raises(RuntimeError, match="bug"):
        registry.extract("pdf", b"x")


def test_extractor_returning_something_other_than_a_document_is_a_contract_error() -> None:
    registry, _ = _registered(FakeExtractor(result={"blocks": []}))

    with pytest.raises(ExtractorContractError, match="did not return a NormalizedDocument"):
        registry.extract("pdf", b"x")


def test_result_stamped_with_a_different_identity_is_a_contract_error() -> None:
    other = NormalizedDocument(
        DocumentFormat.PDF,
        "application/pdf",
        ExtractorIdentity("someone-else", "9"),
        (ExtractedBlock(0, "x", PdfPageLocator(1)),),
    )
    registry, _ = _registered(FakeExtractor("honest", result=other))

    with pytest.raises(ExtractorContractError, match="different extractor identity"):
        registry.extract("pdf", b"x")


def test_result_with_the_same_name_but_another_version_is_a_contract_error() -> None:
    other = NormalizedDocument(
        DocumentFormat.PDF,
        "application/pdf",
        ExtractorIdentity("honest", "2"),
        (ExtractedBlock(0, "x", PdfPageLocator(1)),),
    )
    registry, _ = _registered(FakeExtractor("honest", result=other))

    with pytest.raises(ExtractorContractError, match="different extractor identity"):
        registry.extract("pdf", b"x")


def test_result_blocks_must_use_only_the_registered_locator_classes() -> None:
    registry, _ = _registered(FakeExtractor("alpha", locator=CellLocator(1)))

    with pytest.raises(ExtractorContractError, match="'testfmt.cell' is not among"):
        registry.extract("pdf", b"x")


def test_result_blocks_with_a_registered_locator_class_pass() -> None:
    registry, _ = _registered(
        FakeExtractor(
            "alpha",
            locator_types=frozenset({PdfPageLocator, CellLocator}),
            locator=CellLocator(3),
        )
    )

    assert registry.extract("pdf", b"x").blocks[0].locator == CellLocator(3)
    assert registry.locator_kinds() == ("pdf.page", "testfmt.cell")


def test_document_extraction_error_hierarchy_is_distinct_from_registry_errors() -> None:
    assert not issubclass(UnsupportedFormatError, DocumentExtractionError)
    assert not issubclass(InvalidDocumentError, ExtractorRegistryError)
    assert issubclass(InvalidDocumentError, DocumentExtractionError)
    assert issubclass(ExtractorContractError, ExtractorRegistryError)
