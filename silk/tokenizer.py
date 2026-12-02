"""Pure-Python byte-level UTF-8 tokenizer for SilkLM."""

from __future__ import annotations


class ByteTokenizer:
    """Lossless byte-level tokenizer (vocab_size = 260) requiring no external files."""

    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    UNK_ID = 259
    VOCAB_SIZE = 260

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> list[int]:
        tokens = list(text.encode("utf-8"))
        if add_bos:
            tokens = [self.BOS_ID, *tokens]
        if add_eos:
            tokens.append(self.EOS_ID)
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        raw = bytes(t for t in token_ids if 0 <= t < 256)
        return raw.decode("utf-8", errors="replace")
