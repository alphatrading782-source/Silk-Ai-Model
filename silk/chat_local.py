#!/usr/bin/env python3
"""Talk to a locally trained SILK checkpoint (Stage 3b / Stage 4b chat format).

The SFT corpus uses a plain dialogue format, so the model expects:

    User: <question>
    Assistant: <answer>

The tokenizer is auto-detected as ``tokenizer.json`` next to the checkpoint
(Stage-4 BPE); without it the byte tokenizer is used (Stage-3 models).

Usage:
    python -m silk.chat_local --download                           # 300M chat model from the Hub
    python -m silk.chat_local --prompt "Hello, who are you?"
    python -m silk.chat_local --checkpoint checkpoints/silk_chat.pt  # old 75M model

Type "exit" or press Ctrl-D to leave the interactive loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from silk.model_advanced import SilkLM, SilkModelConfig
from silk.tokenizer import ByteTokenizer
from silk.tokenizer_bpe import load_tokenizer

HF_REPO = "alphatrading2/silk-300m-chat"
DEFAULT_CKPT = Path("checkpoints/silk_300m_chat.pt")


def download(dest: Path, repo: str = HF_REPO) -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {repo}/silk_model.pt ...", flush=True)
    path = hf_hub_download(repo, "silk_model.pt", local_dir=str(dest.parent))
    for name in ("tokenizer.json", "meta.json"):
        try:
            hf_hub_download(repo, name, local_dir=str(dest.parent))
        except Exception:
            pass
    src = Path(path)
    if src.resolve() != dest.resolve():
        src.replace(dest)
    print(f"[OK] {dest} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
    return dest


def find_tokenizer(ckpt: Path, explicit: str | None) -> Path | None:
    """BPE vocab sits next to the checkpoint; fall back to the Stage-4 copy."""
    if explicit:
        return Path(explicit)
    for cand in (ckpt.parent / "tokenizer.json", Path("data/stage4/tokenizer.json")):
        if cand.is_file():
            return cand
    return None


def load(ckpt: Path, device: str, tokenizer_path: Path | None = None):
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SilkModelConfig(**payload["config"])
    model = SilkLM(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    step = int(payload["train_state"]["step"])
    tok = load_tokenizer(tokenizer_path)
    if cfg.vocab_size != len(tok):
        raise SystemExit(
            f"Tokenizer vocab ({len(tok)}) does not match model vocab ({cfg.vocab_size}). "
            "Pass --tokenizer with the tokenizer.json this checkpoint was trained on."
        )
    print(
        f"[Model] step={step} params={model.param_count:,} "
        f"block={cfg.block_size} ({cfg.n_layer}L {cfg.n_head}H {cfg.n_embd}D) "
        f"tokenizer={type(tok).__name__}",
        flush=True,
    )
    return model, cfg, tok


def answer(model, cfg, tok, prompt: str, *, max_new: int, temp: float, top_k: int, top_p: float, rep: float, add_bos: bool = False) -> str:
    text = f"User: {prompt.strip()}\nAssistant:"
    # The Stage-4/5 and smol-smoltalk SFT shards use <|eos|> separators and
    # never contain <|bos|>: the model's BOS embedding is untrained. Prepending
    # it puts the model off-distribution at position 0 (it produced word
    # salad). Only legacy byte-level models (trained with add_bos=True) want it.
    ids = tok.encode(text, add_bos=add_bos)
    idx = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    with torch.inference_mode():
        out = model.generate_tokens(
            idx,
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=rep,
            eos_id=getattr(tok, "eos_id", None),
        )
    raw = tok.decode(out[0, len(ids):].tolist())
    # Stop if the model starts a new turn on its own.
    for stop in ("\nUser:", "\nSystem:", "\nAssistant:"):
        cut = raw.find(stop)
        if cut != -1:
            raw = raw[:cut]
    return raw.strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chat with a local SILK checkpoint")
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--download", action="store_true", help="Fetch weights from the Hub first")
    p.add_argument("--repo", default=HF_REPO, help="Hub repo for --download")
    p.add_argument("--tokenizer", default=None, help="tokenizer.json (auto-detected next to the checkpoint)")
    p.add_argument("--prompt", default=None, help="One-shot prompt (otherwise interactive)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--add-bos", action="store_true",
                   help="Prepend <|bos|> (legacy byte-level models only; Stage-4/5 models were trained without BOS)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint)
    if args.download or not ckpt.is_file():
        ckpt = download(ckpt, args.repo)
    tok_path = find_tokenizer(ckpt, args.tokenizer)
    if tok_path is None:
        print("[!] No tokenizer.json found — falling back to the byte tokenizer", flush=True)
    model, cfg, tok = load(ckpt, args.device, tok_path)

    def ask(q: str) -> None:
        reply = answer(
            model,
            cfg,
            tok,
            q,
            max_new=args.max_new_tokens,
            temp=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            rep=args.repetition_penalty,
            add_bos=args.add_bos,
        )
        print(reply if reply else "(empty reply)", flush=True)

    if args.prompt:
        ask(args.prompt)
        return 0

    print('Type a message, or "exit" to quit.', flush=True)
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.strip().lower() in {"exit", "quit"}:
            return 0
        if not line.strip():
            continue
        print("silk> ", end="", flush=True)
        ask(line)


if __name__ == "__main__":
    sys.exit(main())
