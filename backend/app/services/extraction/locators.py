"""Source locators: where in the original document a block came from.

A locator is a small, immutable, validated value that identifies a position in
the *source document* (not in any derived text). Each kind of position gets its
own locator class, defined next to the extractor that produces it, so adding a
new format never edits this module or any other extractor.

To add a locator kind:

1. Subclass ``SourceLocator`` with ``@dataclass(frozen=True)`` (frozen is
   required; ``slots=True`` is not supported).
2. Set the class attributes ``kind`` (``"<format>.<unit>"``, e.g. ``"pdf.page"``)
   and ``unit`` (the structural unit, e.g. ``"page"``). Both are **class-level
   identity**: never declare a dataclass field called ``kind`` or ``unit``.
3. Declare typed fields whose values are JSON-compatible primitives, validate
   them in ``__post_init__``, and **document the indexing convention** (which
   number a first element gets, whether ranges are inclusive).
4. Implement ``describe()`` for human-readable citations.
5. Return the class from the owning extractor's ``locator_types``; the registry
   adds it to its ``LocatorCatalog``, which rejects a second class claiming the
   same ``kind``.

Only ``PdfPageLocator`` (``app.services.extraction.pdf``) exists today. Other
positions the design is meant to accommodate, none of which is implemented:
paragraphs, sheets, cell ranges, slides, email message bodies, line ranges and
OCR regions.

Where each invariant is enforced
--------------------------------
* **Class definition** (``__init_subclass__``): ``kind`` and ``unit`` are
  well-formed identifiers and ``kind`` ends with ``.<unit>``. Dataclass fields
  do *not* exist yet at this point (``@dataclass`` runs after the class body and
  ``__init_subclass__``), so fields are deliberately not inspected here.
* **Instance construction** (``SourceLocator.__new__``): the class is fully
  decorated by now, so the class contract is re-checked, including that no
  dataclass field is named ``kind`` or ``unit``. Because ``kind`` and ``unit``
  are not fields they cannot be passed to ``__init__``, and because the
  dataclass is frozen they cannot be assigned on an instance.
* **Catalog registration** (``LocatorCatalog``): the same class contract, plus
  uniqueness of ``kind`` among the classes in that catalog.

Boundaries: these guards stop ordinary mistakes and ordinary misuse. They do not
try to defeat deliberate reflection (``object.__setattr__``, writing to an
instance ``__dict__``, reassigning a class attribute such as
``PdfPageLocator.kind``); that is not a security boundary.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, fields
from typing import Any, ClassVar

from app.services.extraction.errors import ConflictingLocatorKindError, InvalidLocatorTypeError

_KIND_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")
_UNIT_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_RESERVED_FIELD_NAMES = ("kind", "unit")


def require_int(value: object, name: str, *, minimum: int) -> int:
    """Validate a locator coordinate: a real ``int`` (not ``bool``) >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _identifier_problem(cls: type) -> str | None:
    """Why ``cls.kind`` / ``cls.unit`` are not valid identifiers, or ``None``."""
    kind = getattr(cls, "kind", None)
    unit = getattr(cls, "unit", None)
    if not isinstance(kind, str) or not _KIND_PATTERN.match(kind):
        return f"{cls.__name__}.kind must be a '<format>.<unit>' identifier such as 'pdf.page'."
    if not isinstance(unit, str) or not _UNIT_PATTERN.match(unit):
        return f"{cls.__name__}.unit must be a lowercase identifier such as 'page'."
    if not kind.endswith(f".{unit}"):
        return f"{cls.__name__}.kind ('{kind}') must end with its unit ('.{unit}')."
    return None


@dataclass(frozen=True)
class SourceLocator:
    """Base class for typed, immutable source locators. Not instantiable itself."""

    kind: ClassVar[str]
    unit: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        problem = _identifier_problem(cls)
        if problem is not None:
            raise TypeError(problem)

    def __new__(cls, *args: Any, **kwargs: Any) -> SourceLocator:
        if cls is SourceLocator:
            raise TypeError("SourceLocator is abstract; use a concrete locator type.")
        problem = locator_class_problem(cls)
        if problem is not None:
            raise TypeError(problem)
        return super().__new__(cls)

    def describe(self) -> str:
        """Short human-readable position, e.g. ``"page 3"``. Never part of the text."""
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form: ``kind`` plus every declared field."""
        data: dict[str, Any] = {"kind": self.kind}
        for field in fields(self):
            data[field.name] = getattr(self, field.name)
        return data


def locator_class_problem(cls: object) -> str | None:
    """Why ``cls`` is not a valid concrete locator class, or ``None`` if it is.

    Must be called on a fully decorated class (dataclass fields are inspected).
    """
    if not (isinstance(cls, type) and issubclass(cls, SourceLocator)):
        return "Locator types must be subclasses of SourceLocator."
    if cls is SourceLocator:
        return "SourceLocator is abstract; use a concrete locator type."
    problem = _identifier_problem(cls)
    if problem is not None:
        return problem
    shadowing = [field.name for field in fields(cls) if field.name in _RESERVED_FIELD_NAMES]
    if shadowing:
        return (
            f"{cls.__name__} declares instance field(s) {shadowing}; 'kind' and 'unit' "
            "are class-level identifiers and must not be dataclass fields."
        )
    return None


class LocatorCatalog:
    """The locator classes known to one scope (in practice, one extractor registry).

    A catalog guarantees that each ``kind`` maps to exactly one class, so a
    serialized ``{"kind": ...}`` can never be ambiguous within it. It is an
    explicit object: nothing is registered by importing a module, there is no
    process-wide state, and every catalog starts empty.

    Registering the *same* class again is a no-op (two extractors may legitimately
    emit the same locator type). A *different* class with an already-used ``kind``
    is rejected, including a class re-created by ``importlib.reload`` or by
    defining the same class twice: it is a distinct class object, so it conflicts
    with the one already in a catalog. Build a fresh catalog (for example with
    ``create_default_registry()``) after a reload.
    """

    def __init__(self) -> None:
        self._by_kind: dict[str, type[SourceLocator]] = {}

    def check(self, locator_types: Iterable[type[SourceLocator]]) -> None:
        """Raise if registering ``locator_types`` would be invalid or conflicting.

        Does not change the catalog. Classes are examined in a deterministic
        order (by kind, then qualified name), so error messages are stable.
        """
        candidates = list(locator_types)
        for candidate in candidates:
            problem = locator_class_problem(candidate)
            if problem is not None:
                raise InvalidLocatorTypeError(problem)
        pending: dict[str, type[SourceLocator]] = {}
        for candidate in sorted(candidates, key=lambda cls: (cls.kind, cls.__module__, cls.__qualname__)):
            existing = self._by_kind.get(candidate.kind) or pending.get(candidate.kind)
            if existing is not None and existing is not candidate:
                raise ConflictingLocatorKindError(
                    f"Locator kind '{candidate.kind}' is already defined by "
                    f"{existing.__module__}.{existing.__qualname__}; "
                    f"{candidate.__module__}.{candidate.__qualname__} cannot use it as well."
                )
            pending[candidate.kind] = candidate

    def register_all(self, locator_types: Iterable[type[SourceLocator]]) -> None:
        """Atomically add ``locator_types``: either all are added or none."""
        candidates = tuple(locator_types)
        self.check(candidates)
        for candidate in candidates:
            self._by_kind[candidate.kind] = candidate

    def kinds(self) -> tuple[str, ...]:
        """Registered kinds in sorted order."""
        return tuple(sorted(self._by_kind))

    def get(self, kind: str) -> type[SourceLocator] | None:
        """Return the locator class registered for ``kind``, or ``None``."""
        return self._by_kind.get(kind)
