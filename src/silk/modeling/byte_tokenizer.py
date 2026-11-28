"""A tiny UTF-8 byte tokenizer for the first from-scratch SILK experiment."""

from __future__ import annotations


class ByteTokenizer:
    """Map UTF-8 text to byte IDs (0..255), with no unknown-token problem."""

    vocab_size = 256
    name = "utf8-byte-v1"

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        if not isinstance(token_ids, list):
            raise TypeError("token_ids must be a list of integers")
        values: list[int] = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError("token IDs must be integers")
            if not 0 <= token_id < self.vocab_size:
                raise ValueError("token IDs must be between 0 and 255")
            values.append(token_id)
        return bytes(values).decode("utf-8", errors="replace")
