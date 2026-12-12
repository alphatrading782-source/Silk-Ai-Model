"""Tokenize the agent SFT corpus into uint16 shards for the trainer.

Input: the text file written by ``silk.agent.sft_data`` (episodes separated by
``</EOS>``). Output: ``train.bin`` / ``val.bin`` / ``meta.json`` next to a copy
of the tokenizer, ready for:

    python -m silk.train_advanced . --tokens data/agent_bpe/train.bin ...

    python -m silk.agent.prepare_sft --in data/agent_sft.txt --out-dir data/agent_bpe
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import List

import numpy as np

from silk.tokenizer_bpe import BpeTokenizer

EOS_MARK = "</EOS>"


def load_episodes(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    parts = [block.strip("\n") for block in raw.split(EOS_MARK)]
    episodes = [block for block in parts if block.strip()]
    if not episodes:
        raise SystemExit(f"no episodes found in {path}")
    return episodes


def fingerprint(episodes: List[str]) -> str:
    digest = hashlib.sha256()
    for text in episodes:
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()[:16]


def write_shard(path: Path, ids: List[int]) -> None:
    np.array(ids, dtype=np.uint16).tofile(str(path))


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tokenize the agent SFT corpus")
    p.add_argument("--in", dest="src", default="data/agent_sft.txt")
    p.add_argument("--out-dir", default="data/agent_bpe")
    p.add_argument("--tokenizer", default="data/sft_bpe/tokenizer.json")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)

    src = Path(args.src)
    if not src.is_file():
        raise SystemExit(f"missing corpus: {src} (run `python -m silk.agent.sft_data` first)")
    candidates = [Path(args.tokenizer), Path("data/sft_bpe/tokenizer.json"),
                  Path("checkpoints/tokenizer.json")]
    tok_path = next((c for c in candidates if c.is_file()), None)
    if tok_path is None:
        raise SystemExit(
            "no tokenizer.json found; pass --tokenizer (expected data/sft_bpe/tokenizer.json "
            "or checkpoints/tokenizer.json)"
        )

    tok = BpeTokenizer.load(tok_path)
    episodes = load_episodes(src)
    rng = random.Random(args.seed)
    rng.shuffle(episodes)

    cut = max(1, int(len(episodes) * (1.0 - args.val_fraction)))
    train_docs, val_docs = episodes[:cut], episodes[cut:]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def tokenize(docs: List[str]) -> List[int]:
        ids: List[int] = []
        for text in docs:
            ids.extend(tok.encode(text, add_bos=True))
            ids.append(tok.eos_id)
        return ids

    train_ids = tokenize(train_docs)
    val_ids = tokenize(val_docs)
    if len(val_ids) < 1_000:
        # Keep a usable validation set even for tiny corpora.
        carry = train_ids[-min(2_000, len(train_ids) // 20):]
        val_ids = list(carry)
        train_ids = train_ids[: len(train_ids) - len(carry)]

    write_shard(out_dir / "train.bin", train_ids)
    write_shard(out_dir / "val.bin", val_ids)
    (out_dir / "tokenizer.json").write_bytes(tok_path.read_bytes())

    chars = sum(len(text) for text in episodes)
    total = len(train_ids) + len(val_ids)
    meta = {
        "tokenizer": "tokenizer.json",
        "vocab_size": len(tok),
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "examples": len(episodes),
        "train_examples": len(train_docs),
        "val_examples": len(val_docs),
        "chars": chars,
        "chars_per_token": round(chars / max(1, total), 3),
        "fingerprint": fingerprint(episodes),
        "dtype": "uint16",
        "source": "silk.agent.sft_data (synthetic protocol traces)",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[agent-bpe] {len(episodes)} episodes -> {out_dir}")
    print(f"[agent-bpe] train {len(train_ids):,} tok / val {len(val_ids):,} tok "
          f"({meta['chars_per_token']} chars/token)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
