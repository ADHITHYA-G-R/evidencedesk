"""Format-independent document extraction foundation.

Public surface: the normalized model (``NormalizedDocument``,
``ExtractedBlock``, ``SourceLocator``...), the ``DocumentExtractor`` protocol,
``ExtractorRegistry`` and the PDF, TXT, CSV, DOCX and XLSX extractors.

This package is deliberately independent of FastAPI, databases and storage; the
persistent processing workflow calls it through ``create_default_registry()``.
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
from app.services.extraction.serialization import (
    LOCATOR_SCHEMA_VERSION,
    LocatorSerializationError,
    deserialize_section,
    deserialize_versioned_locator,
    serialize_section,
    serialize_versioned_locator,
)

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
    "LOCATOR_SCHEMA_VERSION",
    "LocatorCatalog",
    "LocatorSerializationError",
    "NormalizedDocument",
    "PasswordProtectedDocumentError",
    "PdfDocumentExtractor",
    "PdfPageLocator",
    "SectionInfo",
    "SourceLocator",
    "UnsupportedFormatError",
    "create_default_registry",
    "deserialize_section",
    "deserialize_versioned_locator",
    "serialize_section",
    "serialize_versioned_locator",
]
