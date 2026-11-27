"""Domain errors raised by the universal span-first chunking engine.

Error messages intentionally omit raw source text so logs and exception handlers
never leak sensitive document contents.
"""

from __future__ import annotations


class ChunkingError(Exception):
    """Base error for failures in universal document chunking."""


class InvalidChunkingConfigError(ChunkingError, ValueError):
    """Raised when ``ChunkingConfig`` parameters are invalid."""


class OversizedGraphemeError(ChunkingError):
    """An indivisible Unicode extended grapheme cluster exceeds ``max_tokens``.

    Raised rather than splitting a grapheme cluster, emitting ``U+FFFD``,
    exceeding ``max_tokens`` or silently dropping source characters.
    """

    def __init__(
        self,
        *,
        block_index: int,
        char_start: int,
        char_end: int,
        token_count: int,
        max_tokens: int,
    ) -> None:
        self.block_index = block_index
        self.char_start = char_start
        self.char_end = char_end
        self.token_count = token_count
        self.max_tokens = max_tokens
        super().__init__(
            f"Block {block_index} contains an indivisible grapheme cluster at "
            f"[{char_start}:{char_end}] requiring {token_count} tokens, which "
            f"exceeds max_tokens={max_tokens}."
        )


class ChunkingContractError(ChunkingError):
    """A tokenizer or post-condition violated a required chunking invariant."""
