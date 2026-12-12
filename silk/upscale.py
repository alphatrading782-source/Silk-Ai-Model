#!/usr/bin/env python3
"""Grow a trained SILK checkpoint by duplicating its depth (Net2Net style).

The Stage-4/5 model is 20 layers wide-1152 (~302M params with the 16k BPE).
A 600M model trained from scratch would need ~2x the GPU time *and* ~2x the
tokens to reach the same tokens-per-parameter. Instead we start from the
trained weights, duplicate every block (20 -> 40 layers) and continue
pretraining for ~1.5B tokens: the model keeps everything it already learned
and only has to adapt to the new depth.

The duplicate of every block has its attention output projection and MLP down
projection scaled by ``--dup-scale`` (default 0.5) so the stacked pair starts
close to the original function instead of doubling every residual update.

Usage:
    python -m silk.upscale --src silk_model.pt --dst silk_model_up.pt
    python -m silk.upscale --src silk_model.pt --dst silk_model_up.pt \
        --eval-tokens data/stage5/val.bin

The output is a normal trainer checkpoint (fp16 weights + ``train_state`` with
step 0), so the Stage-6 kernel can point ``--resume`` at it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from silk.model_advanced import SilkModelConfig, SilkLM, create_silk_lm

# Copies of a block that are appended after the original get these projections
# halved, so two identical sublayers contribute roughly one sublayer's worth of
# signal at step 0. Pretraining then learns the real depth.
SCALED_SUFFIXES = ("attn.proj.weight", "mlp.w_down.weight")


# ═══════════════════════════════════════════════════════════════════════
# CHECKPOINT I/O
# ═══════════════════════════════════════════════════════════════════════

def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload or "config" not in payload:
        raise SystemExit(f"{path} is not a SILK trainer checkpoint")
    return payload


def count_blocks(state_dict: Dict[str, torch.Tensor]) -> int:
    idx = [int(k.split(".")[1]) for k in state_dict if k.startswith("blocks.")]
    if not idx:
        raise SystemExit("checkpoint contains no transformer blocks")
    return max(idx) + 1


def num_params(state_dict: Dict[str, torch.Tensor], *, tied: bool = True) -> int:
    total = sum(v.numel() for v in state_dict.values())
    if tied and "tok_emb.weight" in state_dict and "lm_head.weight" in state_dict:
        total -= state_dict["lm_head.weight"].numel()
    return total


# ═══════════════════════════════════════════════════════════════════════
# DEPTH UP-SCALING
# ═══════════════════════════════════════════════════════════════════════

def upscale_state_dict(
    state_dict: Dict[str, torch.Tensor],
    factor: int = 2,
    dup_scale: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Return ``(new_state_dict, source_layers)`` with every block repeated.

    ``factor=2`` maps source block ``i`` to target blocks ``2i`` and ``2i+1``.
    Everything outside ``blocks.*`` (embeddings, final norm, head, logit scale)
    is copied unchanged because the width and vocabulary do not change.
    """
    if factor < 2:
        raise SystemExit("--factor must be >= 2")

    n_src = count_blocks(state_dict)
    out: Dict[str, torch.Tensor] = {
        k: v.detach().clone() for k, v in state_dict.items() if not k.startswith("blocks.")
    }

    for src_i in range(n_src):
        prefix = f"blocks.{src_i}."
        block = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        for j in range(factor):
            dst_i = src_i * factor + j
            for name, tensor in block.items():
                value = tensor.detach()
                if j > 0 and name.endswith(SCALED_SUFFIXES):
                    value = value * dup_scale
                out[f"blocks.{dst_i}.{name}"] = value.clone()

    return out, n_src


def build_target_config(cfg_dict: Dict[str, Any], n_layer: int) -> SilkModelConfig:
    cfg = SilkModelConfig(**cfg_dict)
    cfg.n_layer = n_layer
    old = cfg.gradient_checkpointing
    cfg.gradient_checkpointing = True
    if not old:
        print("[cfg] gradient_checkpointing enabled for the larger model")
    return cfg


# ═══════════════════════════════════════════════════════════════════════
# LOSS CHECK (optional, proves the stacked model still speaks)
# ═══════════════════════════════════════════════════════════════════════

def token_window(path: Path, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    ids = torch.from_numpy(np.fromfile(str(path), dtype=np.uint16).astype("int64"))
    if ids.numel() < block_size + 1:
        raise SystemExit(f"{path} has only {ids.numel()} tokens, need {block_size + 1}")
    start = max(0, (ids.numel() - block_size - 1) // 2)
    window = ids[start: start + block_size + 1]
    return window[:-1].unsqueeze(0), window[1:].unsqueeze(0)


@torch.no_grad()
def eval_loss(cfg: SilkModelConfig, state_dict: Dict[str, torch.Tensor],
              tokens: Optional[Path]) -> Optional[float]:
    if tokens is None or not tokens.is_file():
        return None
    model = SilkLM(cfg)
    missing, unexpected = model.load_state_dict(
        {k: v.to(torch.float32) for k, v in state_dict.items()}, strict=False
    )
    if missing or unexpected:
        print(f"[warn] state_dict mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
    model.eval()
    x, y = token_window(tokens, cfg.block_size)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=False):
        _, loss = model(x, y)
    loss_value = float(loss.item())
    del model
    return loss_value


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Depth up-scale a SILK checkpoint")
    p.add_argument("--src", required=True, help="trained checkpoint (silk_model.pt)")
    p.add_argument("--dst", required=True, help="output checkpoint path")
    p.add_argument("--factor", type=int, default=2, help="depth multiplier (2 = double)")
    p.add_argument("--dup-scale", type=float, default=0.5,
                   help="scale for duplicated attention/MLP output projections")
    p.add_argument("--eval-tokens", default=None,
                   help="optional uint16 token file for a before/after loss check")
    p.add_argument("--dry-run", action="store_true", help="report sizes, write nothing")
    args = p.parse_args(argv)

    src = Path(args.src)
    dst = Path(args.dst)

    payload = load_checkpoint(src)
    sd: Dict[str, torch.Tensor] = payload["state_dict"]
    src_cfg = SilkModelConfig(**payload["config"])
    n_src = count_blocks(sd)
    src_step = int(payload.get("train_state", {}).get("step", 0))
    src_val = float(payload.get("train_state", {}).get("best_val_loss", float("nan")))

    print(f"[src] {src}  layers={n_src}  embd={src_cfg.n_embd}  "
          f"vocab={src_cfg.vocab_size}  step={src_step:,}  best_val={src_val:.4f}")
    print(f"[src] {num_params(sd) / 1e6:.1f}M params, dtype={next(iter(sd.values())).dtype}")

    new_sd, n_src = upscale_state_dict(sd, args.factor, args.dup_scale)
    n_dst = n_src * args.factor
    dst_cfg = build_target_config(payload["config"], n_dst)
    want = num_params(new_sd)

    print(f"[dst] {n_dst} layers ({args.factor}x), {want / 1e6:.1f}M params, "
          f"dup_scale={args.dup_scale}")

    # Prove the new checkpoint matches the architecture the trainer will build.
    try:
        with torch.device("meta"):
            probe = SilkLM(dst_cfg)
        expected = set(probe.state_dict())
        del probe
        if expected != set(new_sd):
            diff = sorted(expected ^ set(new_sd))[:5]
            raise SystemExit(f"state_dict/architecture mismatch, e.g. {diff}")
        print("[check] state_dict keys match the target architecture exactly")
    except SystemExit:
        raise
    except Exception as exc:  # meta-device build unsupported on old torch
        print(f"[check] architecture probe skipped: {exc}")

    if args.dry_run:
        size_gb = sum(v.numel() * v.element_size() for v in new_sd.values()) / 1e9
        print(f"[dry-run] would write {dst} ({size_gb:.2f} GB)")
        return 0

    state = {
        "step": 0,
        "epoch": 0,
        "best_val_loss": float("inf"),
        "best_val_ppl": float("inf"),
        "data_fingerprint": "",
        "train_loss_history": [],
        "val_loss_history": [],
        "lr_history": [],
    }

    if args.eval_tokens:
        tokens = Path(args.eval_tokens)
        print("[eval] measuring loss on the source checkpoint ...")
        before = eval_loss(src_cfg, sd, tokens)
        after = eval_loss(dst_cfg, new_sd, tokens)  # type: ignore[arg-type]
        if before is not None and after is not None:
            delta = after - before
            print(f"[eval] loss before {before:.4f} -> after {after:.4f} "
                  f"({delta:+.4f}; retraining closes this)")
        else:
            print(f"[eval] skipped (missing {tokens})")

    out = {
        "config": dst_cfg.to_dict(),
        "state_dict": {k: v.to(torch.float16) for k, v in new_sd.items()},
        "train_state": state,
        "upscaled_from": {
            "src": str(src),
            "src_layers": n_src,
            "src_step": src_step,
            "src_best_val_loss": src_val,
            "factor": args.factor,
            "dup_scale": args.dup_scale,
        },
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    (dst.parent / "train_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    size_gb = dst.stat().st_size / 1e9
    print(f"[done] wrote {dst} ({size_gb:.2f} GB) with step=0; "
          f"point the trainer at it with --resume")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
