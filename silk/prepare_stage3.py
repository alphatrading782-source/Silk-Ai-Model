#!/usr/bin/env python3
"""Build the Stage 3 training mix: general web + Wikipedia + code + math CoT.

The point of this script is to produce *fresh* tokens. The model has already
seen the first 100 MB of FineWeb (Stage 1) and the first 300 MB of Wikipedia
(Stage 2), so those prefixes are skipped to avoid training on the same text
again.

Usage:
    python -m silk.prepare_stage3 --out data/stage3_mix.txt
    python -m silk.prepare_stage3 --out data/stage3_mix.txt --scale 0.5

Output is a single UTF-8 text file; sources are cut into ~1 MB chunks and
shuffled (seeded) so the model does not see 100 MB of code followed by 100 MB
of Wikipedia in one block.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List

MB = 1_000_000


@dataclass
class Source:
    name: str
    target_bytes: int
    skip_bytes: int
    min_chars: int
    loader: Callable[[int], Iterator[str]]  # takes skip_bytes, yields text pieces


def _fineweb(skip_bytes: int) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
    seen = 0
    for item in ds:
        text = item["text"]
        if seen < skip_bytes:
            seen += len(text)
            continue
        yield text


def _wikipedia(skip_bytes: int) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    seen = 0
    for item in ds:
        text = item["text"]
        if seen < skip_bytes:
            seen += len(text)
            continue
        yield text


def _code(skip_bytes: int) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    seen = 0
    for item in ds:
        text = item.get("content") or ""
        if seen < skip_bytes:
            seen += len(text)
            continue
        yield text


def _math_cot(skip_bytes: int) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset("AI-MO/NuminaMath-CoT", split="train", streaming=True)
    seen = 0
    for item in ds:
        problem = item.get("problem") or ""
        solution = item.get("solution") or ""
        text = f"Problem: {problem}\n\nSolution: {solution}\n"
        if seen < skip_bytes:
            seen += len(text)
            continue
        yield text


SOURCES = [
    # General web: skip the first 100 MB already used in Stage 1.
    Source("fineweb", 150 * MB, 100 * MB, 200, _fineweb),
    # Wikipedia: skip the first 300 MB already used in Stage 2.
    Source("wikipedia", 100 * MB, 300 * MB, 200, _wikipedia),
    # Python code (codeparrot is Python-only and streams fast).
    Source("code", 100 * MB, 0, 80, _code),
    # Chain-of-thought math; teaches "Problem / Solution" structure.
    Source("math", 50 * MB, 0, 100, _math_cot),
]


def build(out_path: Path, scale: float = 1.0, chunk_chars: int = 1 * MB) -> None:
    rng = random.Random(42)
    chunks: List[str] = []
    manifest = []

    for src in SOURCES:
        target = int(src.target_bytes * scale)
        collected = 0
        buf: List[str] = []
        buf_len = 0
        print(f"[*] {src.name}: target {target / MB:.0f} MB (skipping {src.skip_bytes / MB:.0f} MB)", flush=True)

        try:
            for text in src.loader(src.skip_bytes):
                text = text.strip()
                if len(text) < src.min_chars:
                    continue
                buf.append(text)
                buf_len += len(text) + 2
                collected += len(text) + 2

                if buf_len >= chunk_chars:
                    chunks.append("\n\n".join(buf))
                    buf = []
                    buf_len = 0
                if collected >= target:
                    break
        except Exception as exc:  # a single bad source must not kill the whole mix
            print(f"    [WARN] {src.name} failed after {collected / MB:.1f} MB: {exc}", flush=True)

        if buf:
            chunks.append("\n\n".join(buf))

        manifest.append((src.name, collected))
        print(f"    [OK] {src.name}: {collected / MB:.1f} MB", flush=True)

    print(f"[*] Shuffling {len(chunks):,} chunks...", flush=True)
    rng.shuffle(chunks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(chunk)
            f.write("\n\n")
            if (i + 1) % 50 == 0:
                print(f"    wrote {i + 1}/{len(chunks)} chunks", flush=True)
    tmp.replace(out_path)

    total = out_path.stat().st_size
    print(f"[OK] Wrote {out_path} ({total / MB:.1f} MB)", flush=True)
    for name, size in manifest:
        print(f"     - {name}: {size / MB:.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Stage 3 training mix")
    parser.add_argument("--out", default="data/stage3_mix.txt")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale all targets (0.5 = half size)")
    parser.add_argument("--force", action="store_true", help="Rebuild even if the output exists")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"[OK] {out} already exists ({out.stat().st_size / MB:.1f} MB); use --force to rebuild")
        return

    build(out, scale=args.scale)


if __name__ == "__main__":
    main()
