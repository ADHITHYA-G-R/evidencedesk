"""Shared defensive parsing helpers for text and Office Open XML formats.

Limits are enforced before or while parsing so a hostile upload cannot expand
into unbounded memory: archive member counts, declared and actual
decompressed sizes, compression ratios, XML size and DTD/entity declarations.
Nothing found inside a document (formulas, macros, external links, embedded
objects) is ever executed or fetched.
"""

from __future__ import annotations

import codecs
import io
import re
import zipfile
import xml.etree.ElementTree as ET

from app.services.extraction.errors import (
    DocumentExtractionError,
    InvalidDocumentError,
    PasswordProtectedDocumentError,
)

MAX_TEXT_CHARACTERS = 5_000_000

ZIP_MAX_ENTRIES = 1_000
ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES = 120 * 1024 * 1024
ZIP_MAX_MEMBER_BYTES = 40 * 1024 * 1024
ZIP_MAX_COMPRESSION_RATIO = 100
ZIP_RATIO_CHECK_MIN_BYTES = 1024 * 1024

_DTD_MARKERS = ("<!DOCTYPE", "<!ENTITY")


def decode_text_document(data: bytes, *, label: str) -> str:
    """Decode UTF-8 (optionally with BOM) or BOM-marked UTF-16 text strictly.

    Undeclared legacy encodings are rejected rather than guessed, because a
    wrong guess silently changes characters (and therefore meaning).
    """
    if not isinstance(data, bytes):
        raise TypeError(f"{label} data must be bytes, got {type(data).__name__}.")
    if not data:
        raise InvalidDocumentError(f"The {label} file is empty.")
    try:
        if data.startswith(codecs.BOM_UTF8):
            text = data[len(codecs.BOM_UTF8):].decode("utf-8")
        elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            text = data.decode("utf-16")
        else:
            text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError(
            f"The {label} file is not valid UTF-8 (or BOM-marked UTF-16). "
            "Re-save it as UTF-8 and upload again."
        ) from exc
    if "\x00" in text:
        raise InvalidDocumentError(f"The {label} file contains binary data.")
    if len(text) > MAX_TEXT_CHARACTERS:
        raise InvalidDocumentError(
            f"The {label} file exceeds the {MAX_TEXT_CHARACTERS:,}-character limit."
        )
    return text


class SafeZipArchive:
    """Read-only, size-bounded view over an OOXML (ZIP) package."""

    def __init__(self, data: bytes, *, label: str) -> None:
        if not isinstance(data, bytes):
            raise TypeError(f"{label} data must be bytes, got {type(data).__name__}.")
        if not data:
            raise InvalidDocumentError(f"The {label} file is empty.")
        self._label = label
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as exc:
            raise InvalidDocumentError(f"The {label} file is not a valid {label} package.") from exc
        except Exception as exc:  # noqa: BLE001
            raise InvalidDocumentError(f"The {label} file could not be opened.") from exc

        infos = self._zip.infolist()
        if len(infos) > ZIP_MAX_ENTRIES:
            raise InvalidDocumentError(
                f"The {label} package has too many entries ({len(infos)} > {ZIP_MAX_ENTRIES})."
            )
        total = 0
        for info in infos:
            if info.flag_bits & 0x1:
                raise PasswordProtectedDocumentError(
                    f"Encrypted or password-protected {label} files are not supported."
                )
            total += info.file_size
            if info.file_size > ZIP_MAX_MEMBER_BYTES:
                raise InvalidDocumentError(
                    f"A {label} package member exceeds the decompressed size limit."
                )
            if (
                info.file_size >= ZIP_RATIO_CHECK_MIN_BYTES
                and info.file_size / max(info.compress_size, 1) > ZIP_MAX_COMPRESSION_RATIO
            ):
                raise InvalidDocumentError(
                    f"The {label} package has a suspicious compression ratio (possible archive bomb)."
                )
        if total > ZIP_MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise InvalidDocumentError(
                f"The {label} package exceeds the total decompressed size limit."
            )
        self._names = {info.filename for info in infos}

    def has(self, name: str) -> bool:
        return name in self._names

    def read(self, name: str) -> bytes:
        """Read one member, enforcing the limit on actual (not declared) bytes."""
        if name not in self._names:
            raise InvalidDocumentError(f"The {self._label} package is missing '{name}'.")
        try:
            with self._zip.open(name) as handle:
                payload = handle.read(ZIP_MAX_MEMBER_BYTES + 1)
        except RuntimeError as exc:
            raise PasswordProtectedDocumentError(
                f"Encrypted or password-protected {self._label} files are not supported."
            ) from exc
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            raise InvalidDocumentError(f"The {self._label} package is corrupt.") from exc
        if len(payload) > ZIP_MAX_MEMBER_BYTES:
            raise InvalidDocumentError(
                f"A {self._label} package member exceeds the decompressed size limit."
            )
        return payload

    def read_xml(self, name: str) -> ET.Element:
        return parse_untrusted_xml(self.read(name), label=self._label)


def _decoded_for_marker_scan(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="ignore")
    return data.decode("utf-8", errors="ignore")


def parse_untrusted_xml(data: bytes, *, label: str) -> ET.Element:
    """Parse XML with DTDs/entities rejected and namespaces stripped from tags/attributes."""
    scan = _decoded_for_marker_scan(data)
    if any(marker in scan for marker in _DTD_MARKERS):
        raise InvalidDocumentError(
            f"The {label} package contains XML DTD or entity declarations, which are not allowed."
        )
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise InvalidDocumentError(f"The {label} package contains malformed XML.") from exc
    except MemoryError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise DocumentExtractionError(f"Unable to parse the {label} package.") from exc
    for element in root.iter():
        if isinstance(element.tag, str) and "}" in element.tag:
            element.tag = element.tag.rsplit("}", 1)[1]
        if element.attrib:
            element.attrib = {
                (key.rsplit("}", 1)[1] if "}" in key else key): value
                for key, value in element.attrib.items()
            }
    return root


_COLUMN_REF = re.compile(r"^([A-Z]{1,3})(\d+)$")


def column_letters_to_index(letters: str) -> int:
    """'A' -> 1, 'Z' -> 26, 'AA' -> 27."""
    index = 0
    for char in letters:
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index


def column_index_to_letters(index: int) -> str:
    letters = ""
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("A") + remainder) + letters
    return letters


def split_cell_reference(reference: str) -> tuple[int, int] | None:
    """'C12' -> (column 3, row 12); ``None`` if not a plain A1 reference."""
    match = _COLUMN_REF.match(reference.strip().upper())
    if match is None:
        return None
    return column_letters_to_index(match.group(1)), int(match.group(2))
