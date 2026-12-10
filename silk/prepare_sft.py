#!/usr/bin/env python3
"""Build the SILK chat / instruction-tuning corpus (Stage 3b SFT).

Streams HuggingFaceTB/smol-smoltalk (conversations written for small models),
turns each conversation into a plain-text dialogue, and writes a shuffled
single-file corpus that the existing trainer can consume unchanged.

Format (deliberately simple, so a byte-level model can learn the roles):

    User: <question>
    Assistant: <answer>

    User: <question>
    Assistant: <answer>

Usage:
    python -m silk.prepare_sft --out data/sft_mix.txt
    python -m silk.prepare_sft --out data/sft_mix.txt --mb 40
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Iterator, List

MB = 1_000_000


def _smoltalk() -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
    for item in ds:
        messages = item.get("messages") or []
        lines: List[str] = []
        for m in messages:
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "user":
                lines.append("User: " + content)
            elif role == "assistant":
                lines.append("Assistant: " + content)
            elif role == "system":
                lines.append("System: " + content)
            else:
                continue
        if len(lines) < 2:
            continue
        text = "\n".join(lines)
        if len(text) < 80 or len(text) > 8000:
            continue
        yield text


def build(out_path: Path, target_bytes: int, chunk_chars: int = 1 * MB) -> None:
    rng = random.Random(42)
    chunks: List[str] = []
    collected = 0
    buf: List[str] = []
    buf_len = 0

    print(f"[*] Building SFT corpus: target {target_bytes / MB:.0f} MB", flush=True)
    for text in _smoltalk():
        buf.append(text)
        buf_len += len(text) + 2
        collected += len(text) + 2
        if buf_len >= chunk_chars:
            chunks.append("\n\n".join(buf))
            buf = []
            buf_len = 0
        if collected >= target_bytes:
            break

    if buf:
        chunks.append("\n\n".join(buf))
    if not chunks:
        raise SystemExit("No conversations collected — check the dataset name/fields")

    print(f"[*] Collected {collected / MB:.1f} MB in {len(chunks):,} chunks; shuffling", flush=True)
    rng.shuffle(chunks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk)
            f.write("\n\n")
    tmp.replace(out_path)
    print(f"[OK] Wrote {out_path} ({out_path.stat().st_size / MB:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the SILK SFT corpus")
    parser.add_argument("--out", default="data/sft_mix.txt")
    parser.add_argument("--mb", type=float, default=40.0, help="Target size in MB")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"[OK] {out} already exists ({out.stat().st_size / MB:.1f} MB)")
        return
    build(out, int(args.mb * MB))


if __name__ == "__main__":
    main()
