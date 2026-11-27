"""Validated versioned serialization for typed ``SourceLocator`` and ``SectionInfo``.

``SourceLocator.to_dict()`` returns the unadorned structural representation
(e.g. ``{"kind": "pdf.page", "page_number": 1}``). Persistence adds an
explicit ``schema_version`` envelope and validates that locator field values are
strict JSON primitives (no ``NaN``/``Inf`` floats, mutable containers or nested
objects), rejecting unknown schemas or unrecognized locator kinds on reload.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import fields
from typing import Any

from app.services.extraction.errors import ExtractorRegistryError
from app.services.extraction.locators import LocatorCatalog, SourceLocator
from app.services.extraction.model import SectionInfo
from app.services.extraction.office import (
    DocxParagraphRangeLocator,
    DocxTableRowsLocator,
    XlsxRowRangeLocator,
)
from app.services.extraction.pdf import PdfPageLocator
from app.services.extraction.text_formats import CsvRowRangeLocator, TextLineRangeLocator

LOCATOR_SCHEMA_VERSION = 1


class LocatorSerializationError(ExtractorRegistryError, ValueError):
    """Raised when a serialized locator or section payload is invalid or unsupported."""


def _default_catalog() -> LocatorCatalog:
    catalog = LocatorCatalog()
    catalog.register_all(
        (
            PdfPageLocator,
            TextLineRangeLocator,
            CsvRowRangeLocator,
            DocxParagraphRangeLocator,
            DocxTableRowsLocator,
            XlsxRowRangeLocator,
        )
    )
    return catalog


def _validate_primitive(value: object, *, field_name: str) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LocatorSerializationError(
                f"Locator field '{field_name}' contains a non-finite float."
            )
        return value
    raise LocatorSerializationError(
        f"Locator field '{field_name}' must be a JSON primitive "
        f"(str, int, float, bool or None), got {type(value).__name__}."
    )


def serialize_versioned_locator(
    locator: SourceLocator,
    *,
    schema_version: int = LOCATOR_SCHEMA_VERSION,
) -> str:
    """Serialize ``locator`` to canonical JSON with an explicit ``schema_version``."""
    if not isinstance(locator, SourceLocator):
        raise TypeError(f"Expected SourceLocator, got {type(locator).__name__}.")
    if isinstance(schema_version, bool) or schema_version != LOCATOR_SCHEMA_VERSION:
        raise LocatorSerializationError(
            f"Unsupported locator schema_version={schema_version!r}; expected {LOCATOR_SCHEMA_VERSION}."
        )

    payload: dict[str, Any] = {
        "schema_version": schema_version,
        "kind": locator.kind,
    }
    for field in fields(locator):
        payload[field.name] = _validate_primitive(
            getattr(locator, field.name),
            field_name=field.name,
        )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def deserialize_versioned_locator(
    raw: str | Mapping[str, Any],
    *,
    catalog: LocatorCatalog | None = None,
) -> SourceLocator:
    """Validate and reconstruct a typed ``SourceLocator`` from versioned JSON."""
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LocatorSerializationError("Invalid locator JSON payload.") from exc
    elif isinstance(raw, Mapping):
        parsed = dict(raw)
    else:
        raise LocatorSerializationError(
            f"Serialized locator must be a JSON string or mapping, got {type(raw).__name__}."
        )

    if not isinstance(parsed, dict):
        raise LocatorSerializationError("Serialized locator must decode to a JSON object.")

    version = parsed.get("schema_version")
    if isinstance(version, bool) or version != LOCATOR_SCHEMA_VERSION:
        raise LocatorSerializationError(
            f"Unsupported or missing locator schema_version: {version!r}."
        )

    kind = parsed.get("kind")
    if not isinstance(kind, str) or not kind:
        raise LocatorSerializationError("Serialized locator is missing a valid 'kind'.")

    active_catalog = catalog if catalog is not None else _default_catalog()
    locator_cls = active_catalog.get(kind)
    if locator_cls is None:
        raise LocatorSerializationError(
            f"Unknown or unregistered locator kind '{kind}'."
        )

    expected_fields = {field.name for field in fields(locator_cls)}
    supplied_fields = {k: v for k, v in parsed.items() if k not in ("schema_version", "kind")}
    if set(supplied_fields) != expected_fields:
        raise LocatorSerializationError(
            f"Locator '{kind}' fields {sorted(supplied_fields)} do not match "
            f"expected fields {sorted(expected_fields)}."
        )

    validated_kwargs = {
        name: _validate_primitive(value, field_name=name)
        for name, value in supplied_fields.items()
    }
    try:
        return locator_cls(**validated_kwargs)
    except (TypeError, ValueError) as exc:
        raise LocatorSerializationError(
            f"Failed to instantiate locator '{kind}': {exc}"
        ) from exc


def serialize_section(section: SectionInfo | None) -> str | None:
    """Serialize optional ``SectionInfo`` to canonical JSON, or ``None``."""
    if section is None:
        return None
    if not isinstance(section, SectionInfo):
        raise TypeError(f"Expected SectionInfo or None, got {type(section).__name__}.")
    return json.dumps(section.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)


def deserialize_section(raw: str | None) -> SectionInfo | None:
    """Reconstruct optional ``SectionInfo`` from stored JSON."""
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LocatorSerializationError("Invalid section JSON payload.") from exc
    if not isinstance(parsed, dict) or set(parsed) != {"heading_path"}:
        raise LocatorSerializationError("Section JSON must contain only 'heading_path'.")
    heading_path = parsed["heading_path"]
    if not isinstance(heading_path, list):
        raise LocatorSerializationError("Section 'heading_path' must be a list.")
    try:
        return SectionInfo(heading_path=tuple(heading_path))
    except (TypeError, ValueError) as exc:
        raise LocatorSerializationError(f"Invalid section payload: {exc}") from exc
