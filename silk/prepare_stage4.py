#!/usr/bin/env python3
"""Stage 4 data pipeline: train a BPE tokenizer and pre-tokenize the corpus.

A 1B-parameter model needs ~1B+ tokens, which is far too much text to tokenize
inside a GPU notebook (it would burn paid-by-the-hour GPU time). This script does
the heavy lifting on any machine, once:

  1. collect the Stage-3 mix (web/wiki/code/math) + the SFT corpus + FineWeb
  2. train a 16k byte-level BPE tokenizer on a ~200 MB sample
  3. tokenize everything into uint16 ``train.bin`` / ``val.bin`` shards
  4. upload tokenizer + shards to a Hugging Face dataset

Training kernels then just download the shards and start stepping.

Usage:
    python -m silk.prepare_stage4 --gb 4.5              # ~1B+ tokens
    python -m silk.prepare_stage4 --gb 4.5 --no-upload  # local only
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterator, List

import numpy as np

MB = 1_000_000
GB = 1_000_000_000

STAGE3_REPO = "alphatrading2/silk-stage3-mix"
STAGE3_FILE = "stage3_mix.txt"
SFT_FILE = Path("data/sft_mix.txt")
FINEWEB_REPO = "HuggingFaceFW/fineweb"
FINEWEB_SHARDS = [
    "sample/10BT/000_00000.parquet",
    "sample/10BT/001_00000.parquet",
    "sample/10BT/002_00000.parquet",
    "sample/10BT/003_00000.parquet",
    "sample/10BT/004_00000.parquet",
    "sample/10BT/005_00000.parquet",
]
OUT_REPO = "alphatrading2/silk-stage4-tokens"


def log(msg: str) -> None:
    print(msg, flush=True)


def download_stage3(root: Path, token: str | None) -> Path:
    from huggingface_hub import hf_hub_download

    dest = root / STAGE3_FILE
    if dest.is_file() and dest.stat().st_size > 300 * MB:
        log(f"[OK] Cached {dest} ({dest.stat().st_size / MB:.0f} MB)")
        return dest
    log("[*] Downloading the Stage-3 mix...")
    path = hf_hub_download(STAGE3_REPO, STAGE3_FILE, repo_type="dataset",
                           local_dir=str(root), token=token)
    src = Path(path)
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    log(f"[OK] {dest} ({dest.stat().st_size / MB:.0f} MB)")
    return dest


def fineweb_batches(root: Path, max_bytes: int, token: str | None) -> Iterator[List[str]]:
    """Yield batches of FineWeb documents until ~max_bytes of text is seen."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    seen = 0
    for shard in FINEWEB_SHARDS:
        if seen >= max_bytes:
            return
        log(f"[*] FineWeb {shard}")
        path = hf_hub_download(FINEWEB_REPO, shard, repo_type="dataset",
                               local_dir=str(root / "fineweb"), token=token)
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
            texts = [t for t in batch.column("text").to_pylist() if t]
            if not texts:
                continue
            seen += sum(len(t) for t in texts)
            yield texts
            if seen >= max_bytes:
                return
        try:
            Path(path).unlink()
        except OSError:
            pass


def build_bpe_sample(root: Path, mix_path: Path, want: int = 200 * MB) -> Path:
    """Write a ~200 MB sample (mix + web) used only for tokenizer training."""
    sample = root / "bpe_sample.txt"
    if sample.is_file() and sample.stat().st_size > 150 * MB:
        log(f"[OK] Cached BPE sample ({sample.stat().st_size / MB:.0f} MB)")
        return sample

    log("[*] Building tokenizer training sample...")
    with open(sample, "wb") as out:
        written = 0
        with open(mix_path, "rb") as src:
            chunk = src.read(30 * MB)
            while chunk and written < want * 0.6:
                out.write(chunk)
                written += len(chunk)
                chunk = src.read(30 * MB)
        log(f"    mix: {written / MB:.0f} MB")
        for texts in fineweb_batches(root, int(want * 0.5), None):
            data = "\n\n".join(texts).encode("utf-8", "ignore")
            out.write(data)
            written += len(data)
            if written >= want:
                break
    log(f"[OK] Sample {sample} ({sample.stat().st_size / MB:.0f} MB)")
    return sample


def tokenize_into(tok, texts: List[str], out, u16: np.ndarray) -> int:
    """Tokenize a document batch and append to an open binary file."""
    if not texts:
        return 0
    total = 0
    buf: List[int] = []
    for ids in tok.encode_texts(texts):
        buf.extend(ids)
        buf.append(tok.eos_id)
        total += len(ids) + 1
        if len(buf) >= 1_000_000:
            np.array(buf, dtype=np.uint16).tofile(out)
            buf.clear()
    if buf:
        np.array(buf, dtype=np.uint16).tofile(out)
    return total


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Stage-4 BPE tokenizer and token shards")
    p.add_argument("--out-dir", default="data/stage4")
    p.add_argument("--gb", type=float, default=4.5, help="Target text size from FineWeb (GB)")
    p.add_argument("--vocab", type=int, default=16384)
    p.add_argument("--min-tokens", type=float, default=1.0e9, help="Minimum tokens to accept")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--hf-token", default=None)
    args = p.parse_args(argv)

    from silk.tokenizer_bpe import BpeTokenizer

    token = args.hf_token
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    mix = download_stage3(root, token)
    sample = build_bpe_sample(root, mix)

    tok_path = root / "tokenizer.json"
    if tok_path.is_file():
        tok = BpeTokenizer.load(tok_path)
        log(f"[OK] Cached tokenizer ({len(tok):,} tokens)")
    else:
        log(f"[*] Training BPE (vocab {args.vocab:,})...")
        tok = BpeTokenizer.train([sample], vocab_size=args.vocab)
        tok.save(tok_path)
        log(f"[OK] {tok_path} (vocab {len(tok):,})")

    train_bin = root / "train.bin"
    if train_bin.is_file() and train_bin.stat().st_size > 0.5 * args.min_tokens * 2:
        log(f"[OK] Cached {train_bin} ({train_bin.stat().st_size / GB:.2f} GB)")
    else:
        total = 0
        with open(train_bin, "wb") as out:
            # 1) Stage-3 mix, read as a stream so 400 MB never sits in RAM twice.
            log(f"[*] Tokenizing {mix.name}...")
            with open(mix, "r", encoding="utf-8", errors="replace") as f:
                carry = ""
                while True:
                    block = f.read(4 * MB)
                    if not block:
                        break
                    block = carry + block
                    cut = block.rfind("\n\n")
                    if cut == -1:
                        carry = block
                        continue
                    head, carry = block[:cut], block[cut:]
                    total += tokenize_into(tok, [head], out, None)
            if carry:
                total += tokenize_into(tok, [carry], out, None)
            log(f"    mix tokens: {total:,}")

            # 2) SFT corpus (small but high value for chat ability).
            if SFT_FILE.is_file():
                text = SFT_FILE.read_text(encoding="utf-8", errors="replace")
                n = tokenize_into(tok, [text], out, None)
                total += n
                log(f"    sft tokens: {n:,}")

            # 3) FineWeb web text for volume.
            log(f"[*] Tokenizing FineWeb (target {args.gb:.1f} GB of text)...")
            for texts in fineweb_batches(root, int(args.gb * GB), token):
                total += tokenize_into(tok, texts, out, None)
        log(f"[OK] {train_bin} ({train_bin.stat().st_size / GB:.2f} GB, {total:,} tokens)")

    # Hold out the tail as validation and trim it off the training shard.
    val_bin = root / "val.bin"
    size = train_bin.stat().st_size
    n_tokens = size // 2
    val_tokens = max(2_000_000, int(n_tokens * 0.004))
    if val_bin.is_file() and val_bin.stat().st_size == val_tokens * 2:
        log(f"[OK] Cached {val_bin} ({val_tokens:,} tokens)")
    else:
        log(f"[*] Splitting validation: last {val_tokens:,} tokens")
        with open(train_bin, "rb+") as f:
            f.seek(size - val_tokens * 2)
            tail = f.read(val_tokens * 2)
            f.truncate(size - val_tokens * 2)
        val_bin.write_bytes(tail)

    meta = {
        "tokenizer": "tokenizer.json",
        "vocab_size": len(tok),
        "train_tokens": (train_bin.stat().st_size // 2),
        "val_tokens": (val_bin.stat().st_size // 2),
        "sources": ["silk-stage3-mix", "sft_mix", "fineweb sample/10BT"],
        "dtype": "uint16",
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[OK] meta: {json.dumps(meta)}")

    if not args.no_upload:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(OUT_REPO, repo_type="dataset", private=False, exist_ok=True)
        for name in ("tokenizer.json", "meta.json", "train.bin", "val.bin"):
            log(f"[HF] Uploading {name}...")
            api.upload_file(path_or_fileobj=str(root / name), path_in_repo=name,
                            repo_id=OUT_REPO, repo_type="dataset")
        log(f"[HF] Done -> https://huggingface.co/datasets/{OUT_REPO}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
