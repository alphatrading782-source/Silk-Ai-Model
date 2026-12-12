#!/usr/bin/env python3
"""Build the Stage-5 corpus: ~3B BPE tokens split into 250M-token parts.

Stage 4 trained on 4.5 GB of text (491M tokens). Stage 5 goes to ~12.7 GB with a
better mix (FineWeb-Edu + code + math + the Stage-3 mix + SFT turns) so the 300M
model finally gets ~10+ tokens per parameter.

The heavy work runs on a Kaggle *CPU* notebook (no GPU quota): stream each
source, tokenize with the frozen Stage-4 tokenizer, write uint16 parts, and
upload every finished part so an interrupted session loses only the current one.

Usage (Kaggle kernel, internet on):
    python -m silk.prepare_stage5

Local dry-run (no web sources, tiny budgets):
    python -m silk.prepare_stage5 --skip-web --fineweb 0 --code 0 --math 0 \
        --mix 800000 --sft 400000 --part-tokens 500000 --no-upload \
        --local-mix data/stage4/stage3_mix.txt --local-sft data/sft_mix.txt
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

import numpy as np

MB = 1_000_000
GB = 1_000_000_000

STAGE3_REPO = "alphatrading2/silk-stage3-mix"
STAGE3_FILE = "stage3_mix.txt"
SFT_REPO = "alphatrading2/silk-sft-mix"
SFT_FILE = "sft_mix.txt"

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_DIR = "sample/10BT"
CODE_REPO = "codeparrot/codeparrot-clean"
MATH_REPO = "open-web-math/open-web-math"

OUT_REPO = "alphatrading2/silk-stage5-tokens"

DEFAULT_BUDGETS = {
    "fineweb": 2_550_000_000,
    "code": 240_000_000,
    "math": 120_000_000,
    "mix": 90_000_000,
    "sft": 12_000_000,
}

VAL_DOCS = 25_000  # first FineWeb-Edu docs, never used for training


def log(msg: str) -> None:
    print(msg, flush=True)


# ═══════════════════════════════════════════════════════════════════════
# SOURCE ITERATORS
# ═══════════════════════════════════════════════════════════════════════

class DocStream:
    """Yields batches of plain-text documents from one source."""

    def __init__(self, name: str, batch_size: int = 1_000) -> None:
        self.name = name
        self.batch_size = batch_size

    def batches(self) -> Iterator[List[str]]:  # pragma: no cover - overridden
        raise NotImplementedError


class ParquetStream(DocStream):
    """Stream one column out of a list of parquet files (local or on the Hub)."""

    def __init__(self, name: str, repo: str, files: Sequence[str], column: str = "text",
                 token: Optional[str] = None, cache_dir: Optional[Path] = None) -> None:
        super().__init__(name)
        self.repo = repo
        self.files = list(files)
        self.column = column
        self.token = token
        self.cache = Path(cache_dir or tempfile.mkdtemp(prefix=f"{name}_"))
        self.skip_docs = 0  # docs consumed for validation, skipped in training

    def _local(self, remote: str) -> Path:
        from huggingface_hub import hf_hub_download

        dest = self.cache / Path(remote).name
        if dest.is_file():
            return dest
        return Path(hf_hub_download(self.repo, remote, repo_type="dataset",
                                    local_dir=str(self.cache), token=self.token))

    def batches(self) -> Iterator[List[str]]:
        import pyarrow.parquet as pq

        skipped = 0
        for remote in self.files:
            path = self._local(remote)
            pf = pq.ParquetFile(path)
            pending: List[str] = []
            for batch in pf.iter_batches(batch_size=self.batch_size, columns=[self.column]):
                texts = [t for t in batch.column(self.column).to_pylist() if t]
                for t in texts:
                    if skipped < self.skip_docs:
                        skipped += 1
                        continue
                    pending.append(t)
                    if len(pending) >= self.batch_size:
                        yield pending
                        pending = []
            if pending:
                yield pending
            try:
                path.unlink()
            except OSError:
                pass


class JsonGzStream(DocStream):
    """Stream ``{"content": ...}`` records out of gzipped JSONL shards."""

    def __init__(self, name: str, repo: str, files: Sequence[str], key: str,
                 token: Optional[str] = None) -> None:
        super().__init__(name)
        self.repo = repo
        self.files = list(files)
        self.key = key
        self.token = token
        self.cache = Path(tempfile.mkdtemp(prefix=f"{name}_"))

    def batches(self) -> Iterator[List[str]]:
        from huggingface_hub import hf_hub_download

        for remote in self.files:
            dest = self.cache / Path(remote).name
            if not dest.is_file():
                dest = Path(hf_hub_download(self.repo, remote, repo_type="dataset",
                                            local_dir=str(self.cache), token=self.token))
            pending: List[str] = []
            with gzip.open(dest, "rt", encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = obj.get(self.key) or ""
                    if len(text) < 200:
                        continue
                    pending.append(text)
                    if len(pending) >= self.batch_size:
                        yield pending
                        pending = []
            if pending:
                yield pending
            try:
                dest.unlink()
            except OSError:
                pass


class TextFileStream(DocStream):
    """Split a big text file on blank lines (our Stage-3 / SFT corpora)."""

    def __init__(self, name: str, path: Path, source: Optional[Path] = None) -> None:
        super().__init__(name)
        self.path = Path(path)
        self.source = Path(source) if source else None
        self.skip_docs = 0

    def batches(self) -> Iterator[List[str]]:
        seen = 0
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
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
                pending: List[str] = []
                for doc in head.split("\n\n"):
                    doc = doc.strip()
                    if len(doc) < 80:
                        continue
                    if seen < self.skip_docs:
                        seen += 1
                        continue
                    pending.append(doc)
                    if len(pending) >= self.batch_size:
                        yield pending
                        pending = []
                if pending:
                    yield pending
            doc = carry.strip()
            if len(doc) >= 80 and seen >= self.skip_docs:
                yield [doc]


# ═══════════════════════════════════════════════════════════════════════
# PART WRITER
# ═══════════════════════════════════════════════════════════════════════

class PartWriter:
    """Writes token ids into <=part_tokens uint16 files, uploading each part."""

    def __init__(self, out_dir: Path, part_tokens: int, on_part=None) -> None:
        self.dir = Path(out_dir) / "parts"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.part_tokens = part_tokens
        self.on_part = on_part
        self.index = -1
        self.count = 0
        self.total = 0
        self.parts: List[dict] = []
        self._buf: List[int] = []
        self._f = None
        self._open()

    def _open(self) -> None:
        self.index += 1
        self.path = self.dir / f"part_{self.index:02d}.bin"
        self._f = open(self.path, "wb")
        self.count = 0
        self._buf = []

    def add(self, ids: Sequence[int]) -> None:
        pos = 0
        n = len(ids)
        while pos < n:
            room = self.part_tokens - self.count
            take = min(room, n - pos)
            self._buf.extend(ids[pos: pos + take])
            self.count += take
            self.total += take
            pos += take
            if len(self._buf) >= 1_000_000:
                self._dump()
            if self.count >= self.part_tokens:
                self._close_part()

    def _dump(self) -> None:
        if self._buf:
            np.array(self._buf, dtype=np.uint16).tofile(self._f)
            self._buf = []

    def _close_part(self) -> None:
        self._dump()
        self._f.close()
        part = {"name": f"parts/{self.path.name}", "tokens": self.count}
        self.parts.append(part)
        log(f"[part] {part['name']}: {self.count:,} tokens (total {self.total:,})")
        if self.on_part is not None:
            self.on_part(self.path, part)
        self._open()

    def close(self) -> None:
        if self.count == 0:
            self._f.close()
            self.path.unlink(missing_ok=True)
            return
        self._close_part()
        # The rollover opened an empty next file; drop it.
        self._f.close()
        self.path.unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════════
# UPLOAD
# ═══════════════════════════════════════════════════════════════════════

def uploader(repo: str, token: Optional[str]):
    if not token:
        return None
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)

    def upload(path: Path, path_in_repo: str) -> None:
        last = None
        for attempt in range(3):
            try:
                api.upload_file(path_or_fileobj=str(path), path_in_repo=path_in_repo,
                                repo_id=repo, repo_type="dataset")
                log(f"[HF] uploaded {path_in_repo}")
                return
            except Exception as exc:  # transient network / hub errors
                last = exc
                time.sleep(10 * (attempt + 1))
        log(f"[HF] upload failed for {path_in_repo}: {last}")

    return upload


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def download_file(repo: str, name: str, local: Optional[Path], token: Optional[str],
                  cache: Path) -> Path:
    if local is not None and Path(local).is_file():
        return Path(local)
    from huggingface_hub import hf_hub_download

    dest = Path(hf_hub_download(repo, name, repo_type="dataset", local_dir=str(cache), token=token))
    return dest


def build_sources(args, cache: Path, token: Optional[str]):
    sources = {}

    if args.fineweb > 0:
        from huggingface_hub import HfApi

        files = [f for f in HfApi(token=token).list_repo_files(FINEWEB_REPO, repo_type="dataset")
                 if f.startswith(FINEWEB_DIR + "/") and f.endswith(".parquet")]
        files.sort()
        if not files:
            raise SystemExit(f"No parquet files under {FINEWEB_DIR} in {FINEWEB_REPO}")
        log(f"[data] FineWeb-Edu: {len(files)} shards")
        sources["fineweb"] = ParquetStream("fineweb", FINEWEB_REPO, files, "text", token, cache)

    if args.code > 0:
        from huggingface_hub import HfApi

        files = sorted(f for f in HfApi(token=token).list_repo_files(CODE_REPO, repo_type="dataset")
                       if f.endswith(".json.gz"))
        log(f"[data] code: {len(files)} shards")
        sources["code"] = JsonGzStream("code", CODE_REPO, files, "content", token)

    if args.math > 0:
        from huggingface_hub import HfApi

        files = sorted(f for f in HfApi(token=token).list_repo_files(MATH_REPO, repo_type="dataset")
                       if f.startswith("data/") and f.endswith(".parquet"))
        log(f"[data] math: {len(files)} shards")
        sources["math"] = ParquetStream("math", MATH_REPO, files, "text", token, cache)

    mix_path = download_file(STAGE3_REPO, STAGE3_FILE, args.local_mix, token, cache)
    sources["mix"] = TextFileStream("mix", mix_path)
    log(f"[data] stage3 mix: {mix_path}")

    sft_path = download_file(SFT_REPO, SFT_FILE, args.local_sft, token, cache)
    sources["sft"] = TextFileStream("sft", sft_path)
    log(f"[data] sft mix: {sft_path}")

    return sources


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build Stage-5 BPE token parts")
    p.add_argument("--out-dir", default="data/stage5")
    p.add_argument("--part-tokens", type=int, default=250_000_000)
    p.add_argument("--fineweb", type=int, default=DEFAULT_BUDGETS["fineweb"])
    p.add_argument("--code", type=int, default=DEFAULT_BUDGETS["code"])
    p.add_argument("--math", type=int, default=DEFAULT_BUDGETS["math"])
    p.add_argument("--mix", type=int, default=DEFAULT_BUDGETS["mix"])
    p.add_argument("--sft", type=int, default=DEFAULT_BUDGETS["sft"])
    p.add_argument("--val-docs", type=int, default=VAL_DOCS,
                   help="FineWeb-Edu docs reserved for validation (skipped in training)")
    p.add_argument("--tokenizer", default="data/stage4/tokenizer.json")
    p.add_argument("--local-mix", default=None)
    p.add_argument("--local-sft", default=None)
    p.add_argument("--skip-web", action="store_true", help="No FineWeb/code/math (dry run)")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--repo", default=OUT_REPO)
    p.add_argument("--hf-token", default=None)
    args = p.parse_args(argv)

    token = args.hf_token or None
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)

    budgets = {
        "fineweb": 0 if args.skip_web else args.fineweb,
        "code": 0 if args.skip_web else args.code,
        "math": 0 if args.skip_web else args.math,
        "mix": args.mix,
        "sft": args.sft,
    }
    budgets = {k: v for k, v in budgets.items() if v > 0}
    if not budgets:
        raise SystemExit("Every source budget is zero")

    from silk.tokenizer_bpe import BpeTokenizer

    tok = BpeTokenizer.load(args.tokenizer)
    log(f"[tok] vocab={len(tok):,} eos={tok.eos_id}")

    sources = build_sources(args, cache, token)
    upload = None if args.no_upload else uploader(args.repo, token)

    # ── validation: reserved FineWeb docs (or mix docs in a dry run) ──
    val_bin = out / "val.bin"
    val_tokens = 0
    if "fineweb" in sources:
        stream = sources["fineweb"]
        reserve = args.val_docs
    else:
        stream = sources["mix"]
        reserve = min(args.val_docs, 200)
    stream.skip_docs = 0  # the first `reserve` docs become validation

    if val_bin.is_file() and val_bin.stat().st_size > 0 and reserve > 0:
        val_tokens = val_bin.stat().st_size // 2
        log(f"[val] cached {val_tokens:,} tokens")
    elif reserve > 0:
        log(f"[val] reserving {reserve:,} {stream.name} docs")
        ids: List[int] = []
        seen = 0
        for batch in stream.batches():
            for text in batch:
                ids.extend(tok.encode_ids(text))
                ids.append(tok.eos_id)
                seen += 1
                if seen >= reserve:
                    break
            if seen >= reserve or len(ids) >= 8_000_000:
                break
        np.array(ids, dtype=np.uint16).tofile(val_bin)
        val_tokens = len(ids)
        log(f"[val] {val_tokens:,} tokens from {seen:,} docs")
        if upload:
            upload(val_bin, "val.bin")
    stream.skip_docs = reserve  # training starts after the reserved docs

    # ── training parts ──
    def on_part(path: Path, part: dict) -> None:
        if upload:
            upload(path, part["name"])

    writer = PartWriter(out, args.part_tokens, on_part=on_part)
    remaining = dict(budgets)
    produced = {k: 0 for k in budgets}
    iters = {k: sources[k].batches() for k in budgets}
    chars_seen = 0
    started = time.time()

    while any(v > 0 for v in remaining.values()):
        active = [k for k, v in remaining.items() if v > 0]
        # Pick the source furthest from its budget so the mix stays proportional.
        name = max(active, key=lambda k: remaining[k] / budgets[k])
        batch = next(iters[name], None)
        if batch is None:
            log(f"[data] {name} exhausted with {remaining[name]:,} tokens left")
            remaining[name] = 0
            continue
        chars_seen += sum(len(t) for t in batch)
        for ids in tok.encode_texts(batch):
            n = len(ids) + 1
            if produced[name] + n > budgets[name]:
                remaining[name] = 0
                break
            writer.add(ids + [tok.eos_id])
            produced[name] += n
        if produced[name] >= budgets[name]:
            remaining[name] = 0
        remaining[name] = max(remaining[name], 0)
        if produced[name] % 50_000_000 < 2_000_000:
            log(f"[data] {name}: {produced[name]:,}/{budgets[name]:,} "
                f"(total {writer.total:,}, {time.time() - started:.0f}s)")

    writer.close()

    train_tokens = writer.total
    meta = {
        "tokenizer": "tokenizer.json",
        "vocab_size": len(tok),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "parts": writer.parts,
        "part_tokens": args.part_tokens,
        "sources": {k: produced[k] for k in produced},
        "chars_per_token": round(chars_seen / max(train_tokens, 1), 3),
        "dtype": "uint16",
        "val_source": "reserved FineWeb-Edu docs" if "fineweb" in budgets else "head of mix",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[done] train={train_tokens:,} val={val_tokens:,} tokens, "
        f"{len(writer.parts)} parts, {meta['chars_per_token']} chars/token")
    log(json.dumps(meta["sources"]))

    if upload:
        try:
            shutil.copyfile(args.tokenizer, out / "tokenizer.json")
        except shutil.SameFileError:
            pass
        upload(out / "meta.json", "meta.json")
        upload(out / "tokenizer.json", "tokenizer.json")
        log(f"[done] https://huggingface.co/datasets/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
