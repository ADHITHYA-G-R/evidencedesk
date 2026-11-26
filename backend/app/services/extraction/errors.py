"""Errors raised by the universal extraction foundation.

Two families, kept apart on purpose:

- ``DocumentExtractionError`` and its subclasses describe a problem with the
  *document itself* (unreadable, protected). Extractors raise only these for
  document problems; the original parser exception is chained as ``__cause__``.
- ``ExtractorRegistryError`` and its subclasses describe a problem with how
  extractors are registered or looked up. They are configuration or caller
  errors, not document errors.

Messages never contain document content.
"""

from __future__ import annotations


class DocumentExtractionError(Exception):
    """An extractor could not produce a normalized document from the input."""


class InvalidDocumentError(DocumentExtractionError):
    """The bytes are empty, corrupt or not a usable document of the format."""


class PasswordProtectedDocumentError(DocumentExtractionError):
    """The document requires a password and cannot be read without one."""


class ExtractorRegistryError(Exception):
    """Base class for registration and resolution problems."""


class UnsupportedFormatError(ExtractorRegistryError):
    """No extractor is registered for the requested document format."""


class DuplicateExtractorError(ExtractorRegistryError):
    """A registration would make format resolution ambiguous."""


class InvalidExtractorError(ExtractorRegistryError):
    """An object offered for registration does not satisfy the extractor contract."""


class ExtractorContractError(ExtractorRegistryError):
    """A registered extractor changed its registered contract or returned output
    that violates it."""


class InvalidLocatorTypeError(ExtractorRegistryError):
    """A class offered to a locator catalog is not a valid concrete locator type."""


class ConflictingLocatorKindError(ExtractorRegistryError):
    """Two different locator classes claim the same ``kind`` in one catalog."""
