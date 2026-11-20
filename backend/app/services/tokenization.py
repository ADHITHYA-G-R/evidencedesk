"""Replaceable tokenization abstractions for chunk sizing."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import tiktoken


@runtime_checkable
class Tokenizer(Protocol):
    """Token encode/decode interface used by the chunking service."""

    def encode(self, text: str) -> list[int]:
        """Convert text into model tokens."""

    def decode(self, tokens: list[int]) -> str:
        """Convert tokens back into text."""

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""


class TikTokenTokenizer:
    """Tokenizer backed by a tiktoken encoding (default: ``cl100k_base``)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding_name = encoding_name
        self._encoding = tiktoken.get_encoding(encoding_name)

    def encode(self, text: str) -> list[int]:
        return self._encoding.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self._encoding.decode(tokens)

    def count(self, text: str) -> int:
        return len(self.encode(text))


def get_default_tokenizer(encoding_name: str = "cl100k_base") -> TikTokenTokenizer:
    """Construct the provisional project tokenizer."""
    return TikTokenTokenizer(encoding_name=encoding_name)
