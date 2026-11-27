"""Replaceable tokenization abstractions for chunk sizing."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import tiktoken


@runtime_checkable
class Tokenizer(Protocol):
    """Token encode/decode interface used by the chunking services."""

    def encode(self, text: str) -> list[int]:
        """Convert text into model tokens."""

    def decode(self, tokens: list[int]) -> str:
        """Convert tokens back into text."""

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""


@runtime_checkable
class ByteTokenTokenizer(Tokenizer, Protocol):
    """Optional extension for tokenizers backed by UTF-8 byte-level tokens.

    Implementations return the exact UTF-8 byte length of each encoded token in
    ``text`` without lossy UTF-8 decoding, so ``sum(lengths)`` equals
    ``len(text.encode("utf-8"))``. Callers must still verify final chunk token
    counts with ``count(substring)`` because BPE merges at slice boundaries can
    differ from whole-block tokenization.
    """

    def encode_token_byte_lengths(self, text: str) -> list[int]:
        """Return the UTF-8 byte length of each token produced for ``text``."""


class TikTokenTokenizer:
    """Tokenizer backed by a tiktoken encoding (default: ``cl100k_base``)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    @property
    def tokenizer_id(self) -> str:
        """Stable, truthful identifier of this tokenizer and encoding."""
        return f"tiktoken:{self.encoding_name}"

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._encoding.decode(tokens)

    def count(self, text: str) -> int:
        return len(self.encode(text))

    def encode_token_byte_lengths(self, text: str) -> list[int]:
        if not text:
            return []
        decode_single = self._encoding.decode_single_token_bytes
        return [len(decode_single(token_id)) for token_id in self._encoding.encode(text)]


def resolve_tokenizer_id(tokenizer: Tokenizer) -> str:
    """Return a truthful identifier for ``tokenizer``.

    Uses ``tokenizer.tokenizer_id`` when the implementation exposes a non-empty
    string; otherwise derives ``custom:<module>.<qualname>`` from the concrete
    class so custom tokenizers are never mislabelled as ``cl100k_base``.
    """
    explicit = getattr(tokenizer, "tokenizer_id", None)
    if explicit is not None:
        if not isinstance(explicit, str) or not explicit.strip() or explicit != explicit.strip():
            raise ValueError(
                "Tokenizer.tokenizer_id must be a non-empty string without leading or "
                "trailing whitespace when provided."
            )
        return explicit
    cls = type(tokenizer)
    return f"custom:{cls.__module__}.{cls.__qualname__}"


def get_default_tokenizer(encoding_name: str = "cl100k_base") -> TikTokenTokenizer:
    """Construct the provisional project tokenizer."""
    return TikTokenTokenizer(encoding_name=encoding_name)
