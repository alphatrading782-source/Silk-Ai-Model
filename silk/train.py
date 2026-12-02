"""Training pipeline for SilkLM with cosine LR schedule, presets, and folder corpus support."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from silk.tokenizer import ByteTokenizer


def _load_corpus(data_path: Path) -> str:
    if data_path.is_file():
        return data_path.read_text(encoding="utf-8", errors="replace")
    if data_path.is_dir():
        parts: list[str] = []
        for ext in ("*.txt", "*.md", "*.py"):
            for p in sorted(data_path.rglob(ext)):
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
        text = "\n\n".join(parts)
        if not text.strip():
            raise ValueError(f"No .txt/.md/.py files with content found in {data_path}")
        return text
    raise FileNotFoundError(f"Training data path not found: {data_path}")


def _cosine_lr(step: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    warmup = max(1, min(50, max_steps // 10))
    if step <= warmup:
        return max_lr * (step / warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def train_silk_model(
    data_path: Path,
    out_dir: Path,
    *,
    preset: str = "nano",
    steps: int = 300,
    batch_size: int = 4,
    grad_accum_steps: int = 2,
    block_size: int | None = None,
    lr: float = 3e-4,
    n_layer: int | None = None,
    n_head: int | None = None,
    n_embd: int | None = None,
    resume: bool = False,
) -> Path:
    """Train SilkLM on a file or directory of text files and save the best checkpoint."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to train SilkLM. Run: pip install -e '.[train]'"
        ) from exc

    from silk.model import SilkLM, SilkModelConfig

    text = _load_corpus(data_path)
    tokenizer = ByteTokenizer()
    tokens = torch.tensor(tokenizer.encode(text, add_bos=True, add_eos=True), dtype=torch.long)

    cfg = SilkModelConfig.from_preset(
        preset,
        **{
            k: v
            for k, v in {
                "block_size": block_size,
                "n_layer": n_layer,
                "n_head": n_head,
                "n_embd": n_embd,
            }.items()
            if v is not None
        },
    )
    if len(tokens) <= cfg.block_size + 1:
        raise ValueError(
            f"Training data too short ({len(tokens)} bytes); need > {cfg.block_size + 1} bytes."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "silk_model.pt"

    if resume and ckpt_path.is_file():
        payload = torch.load(ckpt_path, map_location=device)
        cfg = SilkModelConfig(**payload["config"])
        model = SilkLM(cfg).to(device)
        model.load_state_dict(payload["state_dict"])
        print(f"Resumed SilkLM from {ckpt_path}")
    else:
        model = SilkLM(cfg).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    print(
        f"SilkLM [{preset}] | params={param_count:,} | device={device} | "
        f"amp={use_amp} | corpus_bytes={len(tokens):,}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    split = max(cfg.block_size + 2, int(0.9 * len(tokens)))
    train_data = tokens[:split]
    val_data = tokens[split:] if len(tokens) - split > cfg.block_size + 1 else tokens

    def get_batch(source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(len(source) - cfg.block_size - 1, (batch_size,))
        x = torch.stack([source[i : i + cfg.block_size] for i in ix]).to(device)
        y = torch.stack([source[i + 1 : i + 1 + cfg.block_size] for i in ix]).to(device)
        return x, y

    best_val = float("inf")

    model.train()
    eval_every = max(1, steps // 10)
    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, lr, lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum_steps):
            xb, yb = get_batch(train_data)
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
            assert loss is not None
            scaled = loss / grad_accum_steps
            scaled.backward()
            accum_loss += float(scaled.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                vx, vy = get_batch(val_data)
                _, vloss_t = model(vx, vy)
            vloss = float(vloss_t)
            model.train()
            print(
                f"step {step}/{steps} | lr={cur_lr:.2e} | train_loss={accum_loss:.4f} | val_loss={vloss:.4f}"
            )
            if vloss <= best_val:
                best_val = vloss
                payload: dict[str, Any] = {
                    "config": cfg.to_dict(),
                    "state_dict": model.state_dict(),
                }
                torch.save(payload, ckpt_path)

    (out_dir / "model_config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    return ckpt_path
