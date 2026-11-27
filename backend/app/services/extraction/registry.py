"""A small explicit registry mapping document formats to extractors.

Design rules
------------
* **The caller identifies the format.** The registry never inspects file names
  or bytes to decide what a document is, and file extensions are never proof of
  content. Deciding the format (from upload validation, a stored record, ...)
  belongs to the caller; the selected extractor then validates the bytes
  against its parser and raises ``InvalidDocumentError`` if they are not that
  format. Upload-time checks therefore stay where they are.
* **One extractor per format, enforced at registration.** A second extractor
  claiming an already-registered format, or reusing an identity name, is
  rejected with ``DuplicateExtractorError``; nothing is replaced and there is no
  priority or "last wins". Because ambiguity cannot be registered, resolution
  is a plain deterministic lookup.
* **The registered contract is a snapshot.** ``register`` reads the extractor's
  ``identity``, ``supported_formats`` and ``locator_types`` exactly once,
  validates them and stores immutable copies. Name and format records,
  ``supports()``, ``resolve()`` and result validation all use that snapshot,
  never the extractor's live properties. ``extract()`` additionally re-reads the
  live properties and refuses to run if they no longer equal the snapshot.
  There is no unregister and no re-registration, so the contract cannot be
  reconfigured at run time.
* **One locator catalog per registry.** The locator classes extractors declare
  are added to the registry's ``LocatorCatalog``, which rejects two different
  classes with the same ``kind``.
* **Explicit only.** Extractors are registered by calling ``register``. There is
  no discovery, dynamic import or configuration.

Where each invariant is enforced: *registration* validates types, formats,
locator classes, duplicate names/formats and locator-kind conflicts, all before
any state changes; *extraction* checks for drift before running and checks the
result's type, format, identity and locator classes against the snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.services.extraction.errors import (
    DuplicateExtractorError,
    ExtractorContractError,
    InvalidExtractorError,
    UnsupportedFormatError,
)
from app.services.extraction.interface import DocumentExtractor
from app.services.extraction.locators import LocatorCatalog, SourceLocator
from app.services.extraction.model import DocumentFormat, ExtractorIdentity, NormalizedDocument


@dataclass(frozen=True, slots=True)
class _Registration:
    """Immutable record of what an extractor declared when it was registered."""

    extractor: DocumentExtractor
    identity: ExtractorIdentity
    formats: frozenset[DocumentFormat]
    locator_types: frozenset[type[SourceLocator]]


class ExtractorRegistry:
    """Registers extractors and resolves them by ``DocumentFormat``."""

    def __init__(self) -> None:
        self._by_format: dict[DocumentFormat, _Registration] = {}
        self._by_name: dict[str, _Registration] = {}
        self._locators = LocatorCatalog()

    def register(self, extractor: DocumentExtractor) -> None:
        """Register ``extractor`` for every format it supports, atomically.

        Raises ``InvalidExtractorError`` if the object does not satisfy the
        ``DocumentExtractor`` contract or declares an invalid identity, format
        set or locator set; ``DuplicateExtractorError`` if its name or any of its
        formats is already registered; and ``ConflictingLocatorKindError`` /
        ``InvalidLocatorTypeError`` for locator problems. Every check runs before
        any state is changed, so on error the registry is unchanged.
        """
        registration = _snapshot(extractor)
        name = registration.identity.name
        if name in self._by_name:
            raise DuplicateExtractorError(f"An extractor named '{name}' is already registered.")
        for document_format in sorted(registration.formats, key=lambda item: item.value):
            existing = self._by_format.get(document_format)
            if existing is not None:
                raise DuplicateExtractorError(
                    f"Format '{document_format.value}' is already handled by extractor "
                    f"'{existing.identity.name}'; refusing to register '{name}' as well."
                )
        # Last step that can fail; it validates everything before adding anything.
        self._locators.register_all(registration.locator_types)
        self._by_name[name] = registration
        for document_format in registration.formats:
            self._by_format[document_format] = registration

    def supports(self, document_format: DocumentFormat | str) -> bool:
        """True if an extractor is registered for ``document_format``."""
        parsed = _parse_format(document_format)
        return parsed is not None and parsed in self._by_format

    def resolve(self, document_format: DocumentFormat | str) -> DocumentExtractor:
        """Return the extractor for ``document_format``.

        Raises ``UnsupportedFormatError`` for formats that are unknown to the
        platform or known but without a registered extractor. Use ``extract`` to
        run it with drift and result validation.
        """
        return self._lookup(document_format).extractor

    def supported_formats(self) -> tuple[DocumentFormat, ...]:
        """Registered formats in a stable order (sorted by value)."""
        return tuple(sorted(self._by_format, key=lambda item: item.value))

    def locator_kinds(self) -> tuple[str, ...]:
        """Locator kinds known to this registry, sorted."""
        return self._locators.kinds()

    def extract(self, document_format: DocumentFormat | str, data: bytes) -> NormalizedDocument:
        """Resolve the extractor for ``document_format`` and run it on ``data``.

        Document problems propagate as the extractor's ``DocumentExtractionError``.
        ``ExtractorContractError`` is raised, with the extractor not run, if its
        declared identity, formats or locator types no longer equal what was
        registered; and, after the run, if the result is not a
        ``NormalizedDocument`` of the requested format stamped with the
        *registered* identity and using only the registered locator classes.
        """
        registration = self._lookup(document_format)
        requested = _parse_format(document_format)  # not None: _lookup succeeded
        name = registration.identity.name
        _require_unchanged(registration)

        result = registration.extractor.extract(data)

        if not isinstance(result, NormalizedDocument):
            raise ExtractorContractError(f"Extractor '{name}' did not return a NormalizedDocument.")
        if result.document_format is not requested:
            raise ExtractorContractError(
                f"Extractor '{name}' returned format '{result.document_format.value}' "
                f"for a '{requested.value}' request."
            )
        if result.extractor != registration.identity:
            raise ExtractorContractError(
                f"Extractor '{name}' returned a result stamped with a different "
                "extractor identity than the one it was registered with."
            )
        for block in result.blocks:
            if type(block.locator) not in registration.locator_types:
                raise ExtractorContractError(
                    f"Extractor '{name}' returned a block whose locator kind "
                    f"'{block.locator.kind}' is not among its registered locator types."
                )
        return result

    def _lookup(self, document_format: DocumentFormat | str) -> _Registration:
        parsed = _parse_format(document_format)
        if parsed is None:
            raise UnsupportedFormatError(
                f"'{_label(document_format)}' is not a recognized document format."
            )
        try:
            return self._by_format[parsed]
        except KeyError:
            raise UnsupportedFormatError(
                f"No extractor is registered for format '{parsed.value}'."
            ) from None


def create_default_registry() -> ExtractorRegistry:
    """A new registry holding exactly the extractors that exist today.

    Native PDF, UTF-8 text, CSV, DOCX and XLSX. Returns a fresh instance (with a
    fresh locator catalog) on every call; there is no shared global registry.
    """
    from app.services.extraction.office import DocxDocumentExtractor, XlsxDocumentExtractor
    from app.services.extraction.pdf import PdfDocumentExtractor
    from app.services.extraction.text_formats import CsvDocumentExtractor, TextDocumentExtractor

    registry = ExtractorRegistry()
    registry.register(PdfDocumentExtractor())
    registry.register(TextDocumentExtractor())
    registry.register(CsvDocumentExtractor())
    registry.register(DocxDocumentExtractor())
    registry.register(XlsxDocumentExtractor())
    return registry


def _snapshot(extractor: object) -> _Registration:
    """Read and validate an extractor's declarations once; no registry state touched."""
    if not isinstance(extractor, DocumentExtractor):
        raise InvalidExtractorError(
            "Extractors must provide 'identity', 'supported_formats', "
            "'locator_types' and 'extract'."
        )
    try:
        identity = extractor.identity
        formats = extractor.supported_formats
        locator_types = extractor.locator_types
    except Exception as exc:  # noqa: BLE001 - a property of arbitrary code may fail any way
        raise InvalidExtractorError(
            "Extractor declarations ('identity', 'supported_formats', 'locator_types') "
            "could not be read."
        ) from exc

    if not isinstance(identity, ExtractorIdentity):
        raise InvalidExtractorError("Extractor 'identity' must be an ExtractorIdentity.")
    name = identity.name
    if (
        not isinstance(formats, frozenset)
        or not formats
        or not all(isinstance(item, DocumentFormat) for item in formats)
    ):
        raise InvalidExtractorError(
            f"Extractor '{name}' must declare a non-empty frozenset of DocumentFormat."
        )
    if (
        not isinstance(locator_types, frozenset)
        or not locator_types
        or not all(isinstance(item, type) and issubclass(item, SourceLocator) for item in locator_types)
    ):
        raise InvalidExtractorError(
            f"Extractor '{name}' must declare 'locator_types' as a non-empty frozenset "
            "of SourceLocator subclasses."
        )
    return _Registration(
        extractor=extractor,
        identity=identity,
        formats=frozenset(formats),
        locator_types=frozenset(locator_types),
    )


def _require_unchanged(registration: _Registration) -> None:
    extractor = registration.extractor
    name = registration.identity.name
    try:
        live = (extractor.identity, extractor.supported_formats, extractor.locator_types)
    except Exception as exc:  # noqa: BLE001
        raise ExtractorContractError(
            f"Extractor '{name}' no longer exposes readable registered declarations."
        ) from exc
    registered = (registration.identity, registration.formats, registration.locator_types)
    if live != registered:
        raise ExtractorContractError(
            f"Extractor '{name}' changed its identity, supported formats or locator types "
            "after registration; refusing to run it."
        )


def _parse_format(value: DocumentFormat | str) -> DocumentFormat | None:
    if isinstance(value, DocumentFormat):
        return value
    if isinstance(value, str):
        try:
            return DocumentFormat(value)
        except ValueError:
            return None
    return None


def _label(value: object) -> str:
    return value if isinstance(value, str) else type(value).__name__
