"""The contract a format-specific extractor implements.

An extractor is a pure function of document bytes: no FastAPI request, no
database session, no processing lease, no filesystem path, no I/O beyond the
parser it wraps. That keeps every extractor testable with bytes alone and
leaves storage, leases and transactions to the caller.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.services.extraction.locators import SourceLocator
from app.services.extraction.model import (
    DocumentFormat,
    ExtractorIdentity,
    NormalizedDocument,
)


@runtime_checkable
class DocumentExtractor(Protocol):
    """Turns the bytes of one supported document format into a normalized document.

    Contract
    --------
    * ``identity`` identifies this implementation; it is constant for the life
      of the object, and every result's ``extractor`` equals it. "Constant" is
      enforced: the registry snapshots ``identity``, ``supported_formats`` and
      ``locator_types`` when the extractor is registered and refuses to run an
      extractor whose declarations no longer equal that snapshot.
    * ``locator_types`` is a non-empty ``frozenset`` of the concrete
      ``SourceLocator`` classes this extractor puts on its blocks, also
      constant. Every block of every result uses exactly one of them.
    * ``supported_formats`` is a non-empty ``frozenset`` of the formats this
      extractor handles, also constant. The caller has already decided which
      format the bytes are; the extractor does not guess among formats, but
      still validates that the bytes really are a valid document of its format.
    * ``extract(data)`` takes the complete document as ``bytes`` and returns a
      ``NormalizedDocument`` whose ``document_format`` is in
      ``supported_formats``. It is synchronous and deterministic: the same
      bytes with the same ``identity`` produce an equal result.
    * Block text is verbatim and structural units without text are kept as
      empty blocks (see ``app.services.extraction.model``).
    * Failure: for a problem with the document, raise a subclass of
      ``DocumentExtractionError`` (``InvalidDocumentError``,
      ``PasswordProtectedDocumentError`` or the base class), chaining the
      parser's exception as ``__cause__`` and keeping document content out of
      the message. Passing something that is not ``bytes`` is a programming
      error and raises ``TypeError``. No partial results are returned.
    """

    @property
    def identity(self) -> ExtractorIdentity: ...

    @property
    def supported_formats(self) -> frozenset[DocumentFormat]: ...

    @property
    def locator_types(self) -> frozenset[type[SourceLocator]]: ...

    def extract(self, data: bytes) -> NormalizedDocument: ...
