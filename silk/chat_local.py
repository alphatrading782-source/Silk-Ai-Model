#!/usr/bin/env python3
"""Talk to a locally trained SILK checkpoint (Stage 3b chat format).

The SFT corpus uses a plain dialogue format, so the model expects:

    User: <question>
    Assistant: <answer>

Usage:
    python -m silk.chat_local                                  # uses checkpoints/silk_chat.pt
    python -m silk.chat_local --prompt "Hello, who are you?"
    python -m silk.chat_local --download                        # pull weights from the Hub first

Type "exit" or press Ctrl-D to leave the interactive loop.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from silk.model_advanced import SilkLM, SilkModelConfig
from silk.tokenizer import ByteTokenizer

HF_REPO = "alphatrading2/silk-model"
DEFAULT_CKPT = Path("checkpoints/silk_chat.pt")


def download(dest: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading {HF_REPO}/silk_model.pt ...", flush=True)
    path = hf_hub_download(HF_REPO, "silk_model.pt", local_dir=str(dest.parent))
    src = Path(path)
    if src.resolve() != dest.resolve():
        src.replace(dest)
    print(f"[OK] {dest} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
    return dest


def load(ckpt: Path, device: str):
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = SilkModelConfig(**payload["config"])
    model = SilkLM(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    step = int(payload["train_state"]["step"])
    print(
        f"[Model] step={step} params={model.param_count:,} "
        f"block={cfg.block_size} ({cfg.n_layer}L {cfg.n_head}H {cfg.n_embd}D)",
        flush=True,
    )
    return model, cfg


def answer(model, cfg, prompt: str, *, max_new: int, temp: float, top_k: int, top_p: float, rep: float) -> str:
    tok = ByteTokenizer()
    text = f"User: {prompt.strip()}\nAssistant:"
    ids = tok.encode(text, add_bos=True)
    idx = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    with torch.inference_mode():
        out = model.generate_tokens(
            idx,
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=rep,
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
    p.add_argument("--prompt", default=None, help="One-shot prompt (otherwise interactive)")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    ckpt = Path(args.checkpoint)
    if args.download or not ckpt.is_file():
        ckpt = download(ckpt)
    model, cfg = load(ckpt, args.device)

    def ask(q: str) -> None:
        reply = answer(
            model,
            cfg,
            q,
            max_new=args.max_new_tokens,
            temp=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            rep=args.repetition_penalty,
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
