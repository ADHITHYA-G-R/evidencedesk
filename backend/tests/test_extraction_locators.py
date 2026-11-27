"""Locator identity contract and the locator catalog.

Pure Python: no PDF parsing, database, FastAPI or storage. The catalog is an
explicit object with no global state, so none of these tests can affect another.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from typing import ClassVar

import pytest

from app.services.extraction import (
    ConflictingLocatorKindError,
    InvalidLocatorTypeError,
    LocatorCatalog,
    PdfPageLocator,
    SourceLocator,
    create_default_registry,
)


def _locator_class(kind: str = "testfmt.cell", unit: str = "cell", name: str = "_Locator"):  # noqa: ANN202
    """A new, distinct, fully decorated locator class on every call."""
    return dataclass(frozen=True)(type(name, (SourceLocator,), {"kind": kind, "unit": unit}))


# --------------------------------------------------------------------------
# Class-level identity cannot be replaced through instances
# --------------------------------------------------------------------------


def test_kind_and_unit_are_not_constructor_arguments() -> None:
    with pytest.raises(TypeError):
        PdfPageLocator(1, kind="other.page")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PdfPageLocator(1, unit="other")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        PdfPageLocator(page_number=1, kind="other.page")  # type: ignore[call-arg]


def test_kind_and_unit_cannot_be_assigned_or_deleted_on_an_instance() -> None:
    locator = PdfPageLocator(1)

    for name in ("kind", "unit"):
        with pytest.raises(FrozenInstanceError):
            setattr(locator, name, "x.y")
        with pytest.raises(FrozenInstanceError):
            delattr(locator, name)

    assert (locator.kind, locator.unit) == ("pdf.page", "page")
    assert PdfPageLocator.kind == "pdf.page" and PdfPageLocator.unit == "page"


def test_a_dataclass_field_named_kind_or_unit_is_rejected_at_first_construction() -> None:
    """Dataclass fields do not exist yet when ``__init_subclass__`` runs.

    The class statement therefore succeeds; the shadowing is caught as soon as
    the (by then fully decorated) class is used.
    """

    @dataclass(frozen=True)
    class ShadowsKind(SourceLocator):
        kind: str = "testfmt.cell"
        unit: ClassVar[str] = "cell"

    @dataclass(frozen=True)
    class ShadowsUnit(SourceLocator):
        kind: ClassVar[str] = "testfmt.cell"
        unit: str = "cell"

    for locator_class in (ShadowsKind, ShadowsUnit):
        with pytest.raises(TypeError, match=r"instance field.*class-level"):
            locator_class()


def test_a_required_field_named_kind_cannot_stand_in_for_the_class_level_kind() -> None:
    # Without a class-level value there is nothing for the field to shadow, and
    # the class is rejected when it is defined.
    with pytest.raises(TypeError, match="kind"):

        @dataclass(frozen=True)
        class Chooser(SourceLocator):  # noqa: F841
            kind: str
            unit: ClassVar[str] = "cell"


def test_missing_or_malformed_class_identity_is_rejected_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match="kind"):

        @dataclass(frozen=True)
        class NoKind(SourceLocator):  # noqa: F841
            unit: ClassVar[str] = "cell"

    with pytest.raises(TypeError, match="unit"):

        @dataclass(frozen=True)
        class NoUnit(SourceLocator):  # noqa: F841
            kind: ClassVar[str] = "testfmt.cell"


def test_class_identity_is_rechecked_if_it_was_corrupted_after_definition() -> None:
    corrupted = _locator_class()
    corrupted.kind = "not a valid kind"  # reassigning a class attribute is deliberate misuse...

    with pytest.raises(TypeError, match="kind"):  # ...but an invalid identity is still caught on use
        corrupted()


def test_pdf_page_locator_serialization_and_coordinates_are_unchanged() -> None:
    assert PdfPageLocator(1).to_dict() == {"kind": "pdf.page", "page_number": 1}
    assert PdfPageLocator(12).describe() == "page 12"
    with pytest.raises(ValueError):
        PdfPageLocator(0)


# --------------------------------------------------------------------------
# LocatorCatalog
# --------------------------------------------------------------------------


def test_a_new_catalog_is_empty_and_independent_of_other_catalogs() -> None:
    first, second = LocatorCatalog(), LocatorCatalog()
    first.register_all([PdfPageLocator])

    assert first.kinds() == ("pdf.page",)
    assert second.kinds() == ()
    assert LocatorCatalog().kinds() == ()


def test_defining_a_conflicting_class_has_no_effect_until_it_is_registered() -> None:
    _locator_class("pdf.page", "page")  # same kind as PdfPageLocator, never registered

    registry = create_default_registry()
    assert registry.locator_kinds().count("pdf.page") == 1
    document = registry.extract("txt", b"still constructible")
    assert document.blocks[0].locator.kind == "txt.lines"


def test_registering_the_same_class_again_is_a_no_op() -> None:
    catalog = LocatorCatalog()
    catalog.register_all([PdfPageLocator])
    catalog.register_all([PdfPageLocator])
    catalog.register_all([PdfPageLocator, PdfPageLocator])

    assert catalog.kinds() == ("pdf.page",)


def test_a_different_class_with_an_existing_kind_is_rejected_and_nothing_changes() -> None:
    catalog = LocatorCatalog()
    catalog.register_all([PdfPageLocator])
    impostor = _locator_class("pdf.page", "page", name="ImpostorPage")

    with pytest.raises(ConflictingLocatorKindError, match=r"'pdf\.page'.*PdfPageLocator.*ImpostorPage"):
        catalog.register_all([impostor])

    assert catalog.kinds() == ("pdf.page",)


def test_two_classes_with_one_kind_in_the_same_batch_are_rejected_atomically() -> None:
    catalog = LocatorCatalog()
    good = _locator_class("testfmt.row", "row")
    clash_a = _locator_class("testfmt.cell", "cell", name="A")
    clash_b = _locator_class("testfmt.cell", "cell", name="B")

    with pytest.raises(ConflictingLocatorKindError, match="testfmt.cell"):
        catalog.register_all([good, clash_a, clash_b])

    assert catalog.kinds() == ()  # the valid class was not added either


def test_conflict_reporting_does_not_depend_on_input_order() -> None:
    clash_a = _locator_class("testfmt.cell", "cell", name="A")
    clash_b = _locator_class("testfmt.cell", "cell", name="B")
    messages = []
    for batch in ([clash_a, clash_b], [clash_b, clash_a]):
        with pytest.raises(ConflictingLocatorKindError) as excinfo:
            LocatorCatalog().register_all(batch)
        messages.append(str(excinfo.value))

    assert messages[0] == messages[1]


def test_a_class_recreated_under_the_same_name_conflicts_with_the_original() -> None:
    """Documented reload behaviour: a re-created class is a different class object.

    ``importlib.reload`` of a locator's module (or defining the same class twice)
    yields a distinct class with the same kind. A catalog that already holds the
    original rejects it; a fresh catalog (for example a new default registry)
    accepts it.
    """
    original = _locator_class(name="Reloaded")
    reloaded = _locator_class(name="Reloaded")
    assert original is not reloaded

    catalog = LocatorCatalog()
    catalog.register_all([original])
    with pytest.raises(ConflictingLocatorKindError):
        catalog.register_all([reloaded])

    fresh = LocatorCatalog()
    fresh.register_all([reloaded])
    assert fresh.kinds() == ("testfmt.cell",)


def test_check_validates_without_changing_the_catalog() -> None:
    catalog = LocatorCatalog()
    catalog.check([PdfPageLocator])

    assert catalog.kinds() == ()
    catalog.register_all([PdfPageLocator])
    with pytest.raises(ConflictingLocatorKindError):
        catalog.check([_locator_class("pdf.page", "page")])
    assert catalog.kinds() == ("pdf.page",)


@pytest.mark.parametrize(
    ("candidate", "message"),
    [
        (SourceLocator, "abstract"),
        (int, "subclasses of SourceLocator"),
        ("pdf.page", "subclasses of SourceLocator"),
        (PdfPageLocator(1), "subclasses of SourceLocator"),
        (None, "subclasses of SourceLocator"),
    ],
    ids=["base-class", "unrelated-class", "string", "instance", "None"],
)
def test_catalog_rejects_things_that_are_not_concrete_locator_classes(
    candidate: object, message: str
) -> None:
    catalog = LocatorCatalog()

    with pytest.raises(InvalidLocatorTypeError, match=message):
        catalog.register_all([candidate])  # type: ignore[list-item]

    assert catalog.kinds() == ()


def test_catalog_rejects_a_class_with_an_instance_field_named_kind() -> None:
    @dataclass(frozen=True)
    class ShadowsKind(SourceLocator):
        kind: str = "testfmt.cell"
        unit: ClassVar[str] = "cell"

    catalog = LocatorCatalog()
    with pytest.raises(InvalidLocatorTypeError, match="class-level"):
        catalog.register_all([ShadowsKind])

    assert catalog.kinds() == ()
