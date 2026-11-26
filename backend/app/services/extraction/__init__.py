"""Format-independent document extraction foundation.

Public surface: the normalized model (``NormalizedDocument``,
``ExtractedBlock``, ``SourceLocator``...), the ``DocumentExtractor`` protocol,
``ExtractorRegistry`` and the native ``PdfDocumentExtractor``.

This package is deliberately independent of FastAPI, databases, storage and the
persistent processing workflow, and is not yet used by any of them.
"""

from app.services.extraction.errors import (
    ConflictingLocatorKindError,
    DocumentExtractionError,
    DuplicateExtractorError,
    ExtractorContractError,
    ExtractorRegistryError,
    InvalidDocumentError,
    InvalidExtractorError,
    InvalidLocatorTypeError,
    PasswordProtectedDocumentError,
    UnsupportedFormatError,
)
from app.services.extraction.interface import DocumentExtractor
from app.services.extraction.locators import LocatorCatalog, SourceLocator
from app.services.extraction.model import (
    BlockContentType,
    DocumentFormat,
    ExtractedBlock,
    ExtractorIdentity,
    NormalizedDocument,
    SectionInfo,
)
from app.services.extraction.pdf import PdfDocumentExtractor, PdfPageLocator
from app.services.extraction.registry import ExtractorRegistry, create_default_registry

__all__ = [
    "BlockContentType",
    "ConflictingLocatorKindError",
    "DocumentExtractionError",
    "DocumentExtractor",
    "DocumentFormat",
    "DuplicateExtractorError",
    "ExtractedBlock",
    "ExtractorContractError",
    "ExtractorIdentity",
    "ExtractorRegistry",
    "ExtractorRegistryError",
    "InvalidDocumentError",
    "InvalidExtractorError",
    "InvalidLocatorTypeError",
    "LocatorCatalog",
    "NormalizedDocument",
    "PasswordProtectedDocumentError",
    "PdfDocumentExtractor",
    "PdfPageLocator",
    "SectionInfo",
    "SourceLocator",
    "UnsupportedFormatError",
    "create_default_registry",
]
