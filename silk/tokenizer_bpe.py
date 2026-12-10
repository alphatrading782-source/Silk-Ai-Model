"""BPE tokenizer for SILK Stage 4 (byte-level, 16k vocabulary).

The byte tokenizer spends one token per character, so a 1024-token window holds
only ~1 KB of text. Byte-level BPE packs ~3-4 characters per token, which gives
the model roughly 3-4x more context and makes every parameter work harder.

The trained vocabulary is stored as a single ``tokenizer.json`` next to the
checkpoint, so inference needs no extra files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Tuple

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"


class BpeTokenizer:
    """Thin wrapper around a HuggingFace ``tokenizers`` BPE model."""

    def __init__(self, tokenizer) -> None:  # tokenizers.Tokenizer
        self._tok = tokenizer
        self.pad_id = int(tokenizer.token_to_id(PAD_TOKEN))
        self.bos_id = int(tokenizer.token_to_id(BOS_TOKEN))
        self.eos_id = int(tokenizer.token_to_id(EOS_TOKEN))
        self.unk_id = int(tokenizer.token_to_id(UNK_TOKEN))
        self.vocab_size = int(tokenizer.get_vocab_size())
        # Backwards-compatible names used by the trainer / chat code.
        self.PAD_ID = self.pad_id
        self.BOS_ID = self.bos_id
        self.EOS_ID = self.eos_id
        self.VOCAB_SIZE = self.vocab_size

    # ── construction ──────────────────────────────────────────────────
    @classmethod
    def train(
        cls,
        sample_paths: Iterable[Path],
        vocab_size: int = 16384,
    ) -> "BpeTokenizer":
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from tokenizers.processors import ByteLevel as ByteLevelProcessor

        tok = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = ByteLevelProcessor(trim_offsets=False)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            show_progress=True,
            special_tokens=[PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        files = [str(p) for p in sample_paths if Path(p).is_file()]
        if not files:
            raise SystemExit("No sample files found for BPE training")
        # Callers pass a bounded sample file (see prepare_stage4.py): the trainer
        # streams the listed files, so keep that sample around 200 MB.
        tok.train(files, trainer)

        print(f"[BPE] vocab={tok.get_vocab_size():,} (target {vocab_size:,})", flush=True)
        return cls(tok)

    @classmethod
    def load(cls, path: Path | str) -> "BpeTokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))

    # ── persistence ───────────────────────────────────────────────────
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))
        return path

    # ── text <-> ids ──────────────────────────────────────────────────
    def encode_ids(self, text: str) -> List[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_texts(self, texts: Iterable[str]) -> List[List[int]]:
        return [enc.ids for enc in self._tok.encode_batch(list(texts))]

    def encode(self, text: str, *, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids = self.encode_ids(text)
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: List[int]) -> str:
        ids = [int(t) for t in token_ids if int(t) not in (self.pad_id, self.bos_id, self.eos_id, self.unk_id)]
        return self._tok.decode(ids, skip_special_tokens=True)

    def __len__(self) -> int:
        return self.vocab_size


def load_tokenizer(path: Optional[Path | str] = None):
    """Return a BPE tokenizer if ``path`` exists, else the byte tokenizer."""
    from silk.tokenizer import ByteTokenizer

    if path is not None and Path(path).is_file():
        return BpeTokenizer.load(path)
    return ByteTokenizer()


def tokenizer_info(tok) -> Tuple[int, str]:
    """(vocab_size, human readable kind) — handy for logs."""
    return int(getattr(tok, "vocab_size", getattr(tok, "VOCAB_SIZE", 0))), type(tok).__name__
