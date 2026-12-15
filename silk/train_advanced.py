"""Advanced training pipeline for SilkLM with modern best practices.

Features:
- Cosine LR with warmup + optional decay to min_lr
- Gradient accumulation (simulate large batch)
- Mixed precision (AMP) on CUDA, BF16 preferred
- Gradient clipping (norm=1.0)
- EMA (Exponential Moving Average) of weights for better eval
- Comprehensive logging (train/val loss, LR, throughput)
- Best checkpoint saving by validation perplexity
- Resume from checkpoint (model + optimizer + scheduler + RNG)
- Evaluation with perplexity + bits-per-byte
- Optional: curriculum learning (easy->hard data ordering)
- Optional: data quality filtering
- Optional: background upload of checkpoints to Hugging Face Hub
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import Dataset, DataLoader

from silk.model_advanced import SilkLM, SilkModelConfig, MODEL_PRESETS
from silk.tokenizer import ByteTokenizer
from silk.tokenizer_bpe import load_tokenizer


# ═══════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════

class TokenDataset(Dataset):
    """Memory-mapped token dataset for efficient large-corpus training."""

    def __init__(
        self,
        tokens: torch.Tensor,
        block_size: int,
        *,
        stride: Optional[int] = None,
    ) -> None:
        self.tokens = tokens
        self.block_size = block_size
        self.stride = stride or block_size  # Non-overlapping by default

        # Valid start indices
        max_start = len(tokens) - block_size - 1
        if max_start <= 0:
            raise ValueError(
                f"Corpus too short ({len(tokens)} tokens) for block_size {block_size}"
            )
        self.indices = list(range(0, max_start + 1, self.stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.indices[idx]
        x = self.tokens[start : start + self.block_size]
        y = self.tokens[start + 1 : start + 1 + self.block_size]
        return x.clone(), y.clone()


class ShardedTokenDataset(Dataset):
    """Token dataset across several uint16 ``.bin`` shards.

    Stage 5 is split into ~250M-token parts so the data builder can upload each
    part as it finishes and the hub never holds one multi-GB file. Blocks are
    chosen uniformly by a global index, so shuffling mixes the parts.
    """

    def __init__(self, paths, block_size: int, *, stride: Optional[int] = None) -> None:
        import bisect

        import numpy as np

        self.paths = [Path(p) for p in paths]
        if not self.paths:
            raise ValueError("No token shards given")
        self.block_size = block_size
        self.stride = stride or block_size
        self._bisect = bisect
        self.mmaps = []
        blocks = []
        for path in self.paths:
            if not path.is_file():
                raise FileNotFoundError(f"Token shard not found: {path}")
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            n = (len(mm) - block_size - 1) // self.stride + 1
            if n <= 0:
                raise ValueError(f"Shard too short ({len(mm)} tokens): {path}")
            self.mmaps.append(mm)
            blocks.append(n)
        self.cum = [0]
        for b in blocks:
            self.cum.append(self.cum[-1] + b)

    def __len__(self) -> int:
        return self.cum[-1]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        i = self._bisect.bisect_right(self.cum, idx) - 1
        start = (idx - self.cum[i]) * self.stride
        mm = self.mmaps[i]
        x = torch.from_numpy(mm[start : start + self.block_size].astype("int64"))
        y = torch.from_numpy(mm[start + 1 : start + 1 + self.block_size].astype("int64"))
        return x, y


class MemmapTokenDataset(ShardedTokenDataset):
    """Single-shard convenience wrapper (kept for existing callers)."""

    def __init__(self, path: Path, block_size: int, *, stride: Optional[int] = None) -> None:
        super().__init__([path], block_size, stride=stride)


def _stable_hash(*parts: int) -> int:
    """splitmix64 over integers; stable across processes and well spread.

    A plain FNV chain clusters sequential indices in the high bits, which made
    a 10% mix sample nothing at all. splitmix64's finalizer fixes that.
    """
    mask = 0xFFFFFFFFFFFFFFFF

    def mix64(x: int) -> int:
        x = (x + 0x9E3779B97F4A7C15) & mask
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
        return x ^ (x >> 31)

    h = 0
    for p in parts:
        h = mix64(h ^ (p & mask))
    return h


class MixedTokenDataset(Dataset):
    """Draw ``ratio`` of the training blocks from a second (pretrain) corpus.

    Instruction tuning on a small turn-level corpus collapses the base
    distribution: the model forgets general text and loops. Keeping a steady
    fraction of pretrain blocks in every batch holds it in place. The choice
    is a pure function of (seed, index), so dataloader workers never disagree
    and a resumed run sees the same schedule.
    """

    def __init__(
        self,
        primary: ShardedTokenDataset,
        secondary: ShardedTokenDataset,
        ratio: float,
        *,
        seed: int = 1234,
    ) -> None:
        if not 0.0 <= ratio <= 1.0:
            raise ValueError(f"mix ratio must be in [0, 1], got {ratio}")
        self.primary = primary
        self.secondary = secondary
        self.ratio = ratio
        self.seed = seed
        self._threshold = int(ratio * (1 << 64))

    def __len__(self) -> int:
        return len(self.primary)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ratio <= 0.0:
            return self.primary[idx]
        if _stable_hash(self.seed, idx) < self._threshold:
            mix_idx = _stable_hash(self.seed ^ 0x9E3779B97F4A7C15, idx) % len(self.secondary)
            return self.secondary[mix_idx]
        return self.primary[idx]


def _load_corpus(data_path: Path) -> str:
    """Load text from file or directory of .txt/.md/.py files."""
    if data_path.is_file():
        return data_path.read_text(encoding="utf-8", errors="replace")
    if data_path.is_dir():
        parts: List[str] = []
        for ext in ("*.txt", "*.md", "*.py", "*.json"):
            for p in sorted(data_path.rglob(ext)):
                parts.append(p.read_text(encoding="utf-8", errors="replace"))
        text = "\n\n".join(parts)
        if not text.strip():
            raise ValueError(f"No content found in {data_path}")
        return text
    raise FileNotFoundError(f"Training data path not found: {data_path}")


def _create_dataloaders(
    text: str,
    tokenizer: ByteTokenizer,
    block_size: int,
    batch_size: int,
    val_split: float = 0.05,
    num_workers: int = 0,
    pin_memory: bool = False,
    stride: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create train/val dataloaders from raw text."""
    tokens = torch.tensor(
        tokenizer.encode(text, add_bos=True, add_eos=True),
        dtype=torch.long,
    )

    # Split
    split_idx = int(len(tokens) * (1 - val_split))
    split_idx = max(split_idx, block_size + 2)
    train_tokens = tokens[:split_idx]
    val_tokens = tokens[split_idx:] if len(tokens) - split_idx > block_size + 1 else tokens[-block_size-2:]

    train_ds = TokenDataset(train_tokens, block_size, stride=stride)
    val_ds = TokenDataset(val_tokens, block_size, stride=stride)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader


def _create_memmap_dataloaders(
    train_path,
    val_path: Optional[Path],
    block_size: int,
    batch_size: int,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
    stride: Optional[int] = None,
    mix_path: Optional[Union[str, Path]] = None,
    mix_ratio: float = 0.0,
) -> Tuple[DataLoader, DataLoader]:
    """Dataloaders over pre-tokenized uint16 ``.bin`` shards.

    ``train_path`` may be one path or a list of shards (Stage 5 uses parts).
    ``mix_path`` adds a second corpus whose blocks fill ``mix_ratio`` of each
    epoch (used to keep pretrain knowledge alive during SFT).
    """
    paths = [Path(train_path)] if isinstance(train_path, (str, Path)) else [Path(p) for p in train_path]
    train_ds: Dataset = ShardedTokenDataset(paths, block_size, stride=stride)
    if mix_path is not None and mix_ratio > 0:
        mix_ds = ShardedTokenDataset([Path(mix_path)], block_size, stride=stride)
        train_ds = MixedTokenDataset(train_ds, mix_ds, mix_ratio)
        print(f"[Data] Mixing {mix_ratio:.0%} of blocks from {mix_path} "
              f"({len(mix_ds):,} blocks)", flush=True)
    if val_path is not None and Path(val_path).is_file():
        val_ds = ShardedTokenDataset([Path(val_path)], block_size, stride=stride)
    else:
        print("[Data] No val shard given — validation reuses the training shard", flush=True)
        val_ds = train_ds

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )
    return train_loader, val_loader


# ═══════════════════════════════════════════════════════════════════════
# AMP DTYPE
# ═══════════════════════════════════════════════════════════════════════

def _amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 where tensor cores support it, fp16 otherwise (Turing/Volta T4, P100).

    Kaggle T4s (SM 7.5) have no native bf16 tensor-core path, so autocasting to
    bfloat16 there silently falls back to slow emulation. fp16 + GradScaler is
    the fast supported path on those GPUs.
    """
    if device.type == "cuda":
        supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        if supported:
            return torch.bfloat16
    return torch.float16


# ═══════════════════════════════════════════════════════════════════════
# LR SCHEDULES
# ═══════════════════════════════════════════════════════════════════════

def _cosine_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Cosine decay with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _wsd_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    stable_steps: int,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule — better for large models."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step < warmup_steps + stable_steps:
        return max_lr
    decay_step = step - warmup_steps - stable_steps
    decay_total = max_steps - warmup_steps - stable_steps
    progress = decay_step / max(1, decay_total)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ═══════════════════════════════════════════════════════════════════════
# EMA (EXPONENTIAL MOVING AVERAGE)
# ═══════════════════════════════════════════════════════════════════════

class EMA:
    """Exponential Moving Average of model weights."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, device: str = "cpu") -> None:
        self.decay = decay
        self.shadow = {}
        self.device = device
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().to(device)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Swap model params with EMA shadow (returns original params for restore)."""
        original = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                original[name] = param.detach().clone()
                param.data.copy_(self.shadow[name])
        return original

    @torch.no_grad()
    def restore(self, model: nn.Module, original: Dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            if name in original:
                param.data.copy_(original[name])


# ═══════════════════════════════════════════════════════════════════════
# TRAINING STATE
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class TrainState:
    step: int = 0
    epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_ppl: float = float("inf")
    data_fingerprint: str = ""
    train_loss_history: List[float] = field(default_factory=list)
    val_loss_history: List[float] = field(default_factory=list)
    lr_history: List[float] = field(default_factory=list)
    # "optimizer": step counts optimizer updates (one per grad_accum micro-batches).
    # Checkpoints written before 2026-12-15 lack this key and counted micro-batches;
    # see the conversion on resume.
    step_unit: str = "optimizer"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainState":
        return cls(**d)


# ═══════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def train_silk_model_advanced(
    data_path: Path,
    out_dir: Path,
    *,
    preset: str = "small",
    steps: int = 5000,
    batch_size: int = 8,
    grad_accum_steps: int = 4,
    block_size: Optional[int] = None,
    rope_yarn_factor: float = 0.0,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    lr_scale: float = 1.0,
    warmup_steps: int = 200,
    weight_decay: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    grad_clip: float = 1.0,
    eval_every: int = 500,
    eval_batches: int = 200,
    log_every: int = 50,
    save_every: int = 1000,
    seed: int = 42,
    device: Optional[str] = None,
    num_workers: int = 0,
    stride: Optional[int] = None,
    ema_decay: float = 0.9999,
    use_amp: bool = True,
    lr_schedule: str = "cosine",  # "cosine" or "wsd"
    stable_steps: int = 0,  # for WSD
    resume: bool = False,
    reset_best: bool = False,
    compile_model: bool = False,
    hf_repo: Optional[str] = None,
    hf_token: Optional[str] = None,
    max_hours: float = 0.0,
    tokenizer_path: Optional[str] = None,
    tokens_path: Optional[Union[str, List[str]]] = None,
    val_tokens_path: Optional[str] = None,
    mix_tokens_path: Optional[str] = None,
    mix_ratio: float = 0.0,
    optim: str = "adamw",
    use_ema: bool = True,
    grad_checkpoint: bool = False,
) -> Path:
    """Train SilkLM with advanced best practices."""

    # Setup
    torch.manual_seed(seed)
    random.seed(seed)

    # Throttle the whole schedule with one number. Resumed runs keep the same
    # cosine shape, but a run whose val loss stopped improving can drop the
    # amplitude (e.g. 0.6x) instead of restarting the optimisation from scratch.
    if not lr_scale > 0:
        raise ValueError(f"lr_scale must be positive, got {lr_scale}")
    if lr_scale != 1.0:
        lr = lr * lr_scale
        min_lr = min_lr * lr_scale
    if not 0.0 <= mix_ratio <= 1.0:
        raise ValueError(f"mix_ratio must be in [0, 1], got {mix_ratio}")
    if mix_ratio > 0 and not mix_tokens_path:
        raise ValueError("mix_ratio > 0 needs mix_tokens_path")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device_obj = torch.device(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "silk_model.pt"
    # The canonical checkpoint is refreshed every save_every steps with whatever
    # the weights are *now*. Without a separate copy, a run whose val loss has
    # started drifting upward overwrites its own best model within 500 steps.
    best_ckpt_path = out_dir / "silk_model_best.pt"
    ema_ckpt_path = out_dir / "silk_model_ema.pt"
    state_path = out_dir / "train_state.json"
    config_path = out_dir / "model_config.json"

    print(f"[Config] Device: {device}")
    print(f"[Config] Preset: {preset}")
    print(
        f"[Config] Steps: {steps} optimizer steps (Batch {batch_size} x GradAccum "
        f"{grad_accum_steps} x Block {block_size or 'preset'}; "
        f"{batch_size * grad_accum_steps} micro-batches per step)"
    )
    print(f"[Config] LR: {lr}, MinLR: {min_lr}, Warmup: {warmup_steps}")
    if lr_scale != 1.0:
        print(f"[Config] LR scale: {lr_scale} (applied to LR and MinLR)")
    amp_dtype = _amp_dtype(device_obj)
    print(f"[Config] EMA decay: {ema_decay}, AMP: {use_amp and device == 'cuda'} ({amp_dtype})")

    # Optional off-machine backup of checkpoints
    backup = HFBackup(hf_repo, token=hf_token) if hf_repo else None

    # Load data
    print("[Data] Loading corpus...")
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer_path:
        print(f"[Data] Tokenizer: {type(tokenizer).__name__} vocab={len(tokenizer):,}")

    if tokens_path:
        # Stage 4/5 path: the corpus is already tokenized into uint16 .bin shards,
        # so we never hold hundreds of MB of text (or int64 ids) in RAM.
        tokens_files = (
            [Path(tokens_path)] if isinstance(tokens_path, (str, Path))
            else [Path(p) for p in tokens_path]
        )
        for tokens_file in tokens_files:
            if not tokens_file.is_file():
                raise FileNotFoundError(f"Tokenized corpus not found: {tokens_file}")
        n_tokens = sum(f.stat().st_size // 2 for f in tokens_files)
        total_bytes = sum(f.stat().st_size for f in tokens_files)
        print(f"[Data] Pre-tokenized corpus: {n_tokens:,} tokens "
              f"({total_bytes / 1e9:.2f} GB) in {len(tokens_files)} shard(s)")
        text = ""
        corpus_fp = hashlib.sha256(
            (f"{n_tokens}:{total_bytes}:" + ",".join(f.name for f in tokens_files)).encode()
        ).hexdigest()[:16]
        if not tokenizer_path:
            raise SystemExit("--tokens requires --tokenizer (the vocab must match the shards)")
    else:
        text = _load_corpus(data_path)
        print(f"[Data] Corpus: {len(text):,} chars")
        # Fingerprint the corpus so resuming on a different dataset resets the old
        # (incomparable) best val loss instead of silently blocking every save.
        corpus_fp = hashlib.sha256(
            (f"{len(text)}:" + text[:500_000] + text[-500_000:]).encode("utf-8", "ignore")
        ).hexdigest()[:16]

    # Resume payload must be loaded BEFORE the optimizer/EMA are built: otherwise
    # they stay bound to a model instance that is later replaced, and no gradients
    # ever reach the optimizer (silent no-op training / AMP scaler assertion).
    payload = None
    if resume and ckpt_path.is_file() and state_path.is_file():
        print(f"[Resume] Loading from {ckpt_path}")
        payload = torch.load(ckpt_path, map_location=device_obj)

    # Model config
    if payload is not None:
        cfg = SilkModelConfig(**payload["config"])
        # Context extension: the checkpoint's block_size is whatever it was trained
        # at, so an explicit --block-size on resume must override it (otherwise the
        # flag is silently ignored and we keep training at the old length).
        if block_size is not None and block_size != cfg.block_size:
            print(f"[Resume] Context extension: block_size {cfg.block_size} -> {block_size}")
            cfg.block_size = block_size
        if rope_yarn_factor and rope_yarn_factor > 1.0:
            print(f"[Resume] Enabling YaRN RoPE scaling, factor={rope_yarn_factor}")
            cfg.rope_scaling = {"type": "yarn", "factor": float(rope_yarn_factor)}
    else:
        cfg = SilkModelConfig.from_preset(
            preset,
            **{k: v for k, v in {"block_size": block_size}.items() if v is not None}
        )
        if tokenizer_path:
            cfg.vocab_size = len(tokenizer)
            print(f"[Model] Vocab from tokenizer: {cfg.vocab_size:,}")
        if rope_yarn_factor and rope_yarn_factor > 1.0:
            cfg.rope_scaling = {"type": "yarn", "factor": float(rope_yarn_factor)}
    if grad_checkpoint:
        cfg.gradient_checkpointing = True
    print(f"[Model] {cfg.n_layer}L, {cfg.n_head}H, {cfg.n_kv_head}KV, {cfg.n_embd}D, block={cfg.block_size}")
    print(f"[Model] Gradient checkpointing: {cfg.gradient_checkpointing}")
    print(f"[Model] Attn: {cfg.attn_type}, Parallel: {cfg.parallel_block}, QKNorm: {cfg.qk_norm}")

    # Create model
    model = SilkLM(cfg).to(device_obj)
    if payload is not None:
        model.load_state_dict(payload["state_dict"])
    if tokenizer_path and cfg.vocab_size != len(tokenizer):
        raise SystemExit(
            f"Tokenizer vocab ({len(tokenizer)}) does not match model vocab ({cfg.vocab_size}). "
            "Start a fresh run or pass the tokenizer the checkpoint was trained with."
        )
    print(f"[Model] Parameters: {model.param_count:,}")

    if compile_model and hasattr(torch, "compile") and device == "cuda":
        print("[Model] Compiling with torch.compile...")
        model = torch.compile(model)

    # Optimizer
    # Separate weight decay for different param groups
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "logit_scale" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    if optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
        except ImportError as exc:  # pragma: no cover - host dependent
            raise SystemExit("--optim adamw8bit needs bitsandbytes (pip install bitsandbytes)") from exc
        optimizer = bnb.optim.AdamW8bit(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=eps,
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=eps,
            fused=(device == "cuda"),
        )
    if payload is not None:
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        else:
            print("[Resume] No optimizer state in checkpoint — Adam restarts fresh")

    # EMA (exponential moving average of the weights). A 1B model needs ~8 GB of
    # extra fp32 shadow weights, so it is optional there.
    ema: Optional[EMA] = None
    if use_ema and ema_decay > 0:
        ema = EMA(model, decay=ema_decay, device=device)
        if payload is not None and ema_ckpt_path.is_file():
            ema.shadow = torch.load(ema_ckpt_path, map_location=device_obj)
    else:
        print("[EMA] Disabled")

    # AMP scaler
    scaler = GradScaler(enabled=(use_amp and device == "cuda"))
    if payload is not None and "scaler" in payload:
        try:
            scaler.load_state_dict(payload["scaler"])
        except (RuntimeError, ValueError):
            # Compact checkpoints don't carry a scaler; a bf16->fp16 change makes
            # the old scaling factor irrelevant anyway.
            pass

    # Data loaders
    if tokens_path:
        train_loader, val_loader = _create_memmap_dataloaders(
            tokens_files, Path(val_tokens_path) if val_tokens_path else None,
            cfg.block_size, batch_size,
            stride=stride, num_workers=num_workers, pin_memory=(device == "cuda"),
            mix_path=mix_tokens_path, mix_ratio=mix_ratio,
        )
    else:
        train_loader, val_loader = _create_dataloaders(
            text, tokenizer, cfg.block_size, batch_size,
            stride=stride, num_workers=num_workers, pin_memory=(device == "cuda"),
        )
    print(f"[Data] Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Training state
    state = TrainState()
    start_step = 0

    if payload is not None:
        raw_state = payload["train_state"]
        legacy_units = "step_unit" not in raw_state
        state = TrainState.from_dict(raw_state)
        if legacy_units:
            # Before 2026-12-15 the loop counted micro-batches: `--steps 107000`
            # with grad_accum 16 performed only 6,687 optimizer updates. Recover
            # the real number of updates from the history (one entry per update).
            real_steps = len(state.train_loss_history)
            print(
                f"[Resume] Legacy checkpoint: step {state.step:,} was micro-batches; "
                f"treating it as {real_steps:,} optimizer steps"
            )
            state.step = real_steps
        state.step_unit = "optimizer"
        start_step = state.step
        if reset_best or state.data_fingerprint != corpus_fp:
            state.best_val_loss = float("inf")
            state.best_val_ppl = float("inf")
            if state.data_fingerprint:
                print("[Resume] Corpus changed — best val loss reset, first eval becomes the new best")
            else:
                print("[Resume] No corpus fingerprint in checkpoint — best val loss reset")
        print(f"[Resume] Resumed at step {start_step}")

    state.data_fingerprint = corpus_fp

    # Training loop.
    #
    # One `step` is one OPTIMIZER update, built from grad_accum_steps
    # micro-batches. `--steps S` therefore always means S updates —
    # S * batch_size * grad_accum_steps * block_size tokens — no matter how
    # the gradient accumulation is configured. (Before 2026-12-15 the loop
    # counted micro-batches, so every Kaggle kernel asking for N steps with
    # grad_accum 16 silently ran N/16 updates: the Stage-5 "3.0B token" run
    # actually consumed 146M tokens and the 352-step SFT only 6% of one epoch.)
    model.train()
    train_iter = iter(train_loader)
    tokens_seen = 0
    step_start_time = time.time()
    run_start_time = time.time()

    def _next_micro_batch():
        nonlocal train_iter
        try:
            return next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            state.epoch += 1
            return next(train_iter)

    for step in range(start_step + 1, steps + 1):
        # Wall-clock guard: notebook hosts hard-kill long sessions, so stop
        # cleanly (save + final eval) before the host pulls the plug.
        if max_hours > 0 and (time.time() - run_start_time) >= max_hours * 3600:
            print(
                f"[Stop] Wall-clock budget {max_hours:.1f}h reached at step {step - 1}; "
                f"saving checkpoint and exiting"
            )
            break

        # LR schedule (optimizer steps)
        if lr_schedule == "wsd":
            cur_lr = _wsd_lr(step, steps, lr, min_lr, warmup_steps, stable_steps)
        else:
            cur_lr = _cosine_lr(step, steps, lr, min_lr, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        # Gradient accumulation: grad_accum_steps micro-batches per update
        accum_loss = 0.0
        micro_tokens = 0
        for _ in range(grad_accum_steps):
            xb, yb = _next_micro_batch()
            xb = xb.to(device_obj, non_blocking=True)
            yb = yb.to(device_obj, non_blocking=True)
            micro_tokens += xb.numel()

            with autocast(device_type=device, dtype=amp_dtype, enabled=(use_amp and device == "cuda")):
                _, loss = model(xb, yb)
                assert loss is not None
                loss = loss / grad_accum_steps

            scaler.scale(loss).backward()
            accum_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        # EMA update
        if ema is not None:
            ema.update(model)

        state.step = step
        state.train_loss_history.append(accum_loss)
        state.lr_history.append(cur_lr)
        tokens_seen += micro_tokens

        # Logging
        if step % log_every == 0:
            elapsed = time.time() - step_start_time
            toks_per_sec = tokens_seen / elapsed if elapsed > 0 else 0
            print(
                f"step {step}/{steps} | lr={cur_lr:.2e} | "
                f"loss={state.train_loss_history[-1]:.4f} | "
                f"{toks_per_sec:,.0f} tok/s | epoch={state.epoch}"
            )
            tokens_seen = 0
            step_start_time = time.time()

        # Evaluation
        if step % eval_every == 0 or step == steps:
            val_loss = _evaluate(model, val_loader, device_obj, use_amp, eval_batches)
            val_ppl = math.exp(min(val_loss, 20))
            state.val_loss_history.append(val_loss)

            print(
                f"  >>> VAL step {step} | loss={val_loss:.4f} | ppl={val_ppl:.2f} | "
                f"bpb={val_loss / math.log(2):.4f}"
            )

            # Save best
            if val_loss < state.best_val_loss:
                state.best_val_loss = val_loss
                state.best_val_ppl = val_ppl
                _save_checkpoint(model, optimizer, scaler, state, cfg, ckpt_path, weights_only=True)
                _save_checkpoint(model, optimizer, scaler, state, cfg, best_ckpt_path, weights_only=True)
                _save_ema(ema, ema_ckpt_path)
                if backup is not None:
                    backup.queue(ckpt_path, ema_ckpt_path, state_path, best_ckpt_path)
                print(f"  >>> New best! Saved to {ckpt_path} and {best_ckpt_path.name}")

        # Periodic save
        if step % save_every == 0:
            periodic_path = out_dir / f"silk_model_step{step}.pt"
            _save_checkpoint(model, optimizer, scaler, state, cfg, periodic_path, weights_only=True)
            _save_ema(ema, out_dir / f"silk_model_ema_step{step}.pt")
            _prune_periodic_checkpoints(out_dir, keep=1)
            # Also refresh the canonical files so an interrupted session can
            # resume from the latest step, and mirror them to the Hub.
            _save_checkpoint(model, optimizer, scaler, state, cfg, ckpt_path, weights_only=True)
            _save_ema(ema, ema_ckpt_path)
            if backup is not None:
                backup.queue(ckpt_path, ema_ckpt_path, state_path, config_path)
                print(f"  >>> Checkpoint step {step} queued for Hub backup")

    # Persist the exact stopping step: a wall-clock cut-off or a step count that
    # is not a multiple of save_every would otherwise lose the tail of the run.
    if state.step > start_step:
        _save_checkpoint(model, optimizer, scaler, state, cfg, ckpt_path, weights_only=True)
        _save_ema(ema, ema_ckpt_path)
        print(f"[Save] Stored step {state.step} in {ckpt_path}")

    # Final eval with EMA weights
    if ema is not None:
        print("[Final] Evaluating with EMA weights...")
        original = ema.apply_shadow(model)
    final_val_loss = _evaluate(model, val_loader, device_obj, use_amp, eval_batches)
    final_val_ppl = math.exp(min(final_val_loss, 20))

    print(f"[Final] val_loss={final_val_loss:.4f} | ppl={final_val_ppl:.2f}")

    # Save final EMA as primary if better (keep the EMA weights in the saved file)
    if final_val_loss < state.best_val_loss:
        state.best_val_loss = final_val_loss
        state.best_val_ppl = final_val_ppl
        _save_checkpoint(model, optimizer, scaler, state, cfg, ckpt_path, weights_only=True)
        _save_checkpoint(model, optimizer, scaler, state, cfg, best_ckpt_path, weights_only=True)
        _save_ema(ema, ema_ckpt_path)
        if backup is not None:
            backup.queue(ckpt_path, ema_ckpt_path, best_ckpt_path)
        print(f"[Final] EMA model is best, saved as primary checkpoint")

    if ema is not None:
        ema.restore(model, original)

    # Save config
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    state_path.write_text(json.dumps(state.to_dict(), indent=2), encoding="utf-8")

    if backup is not None:
        backup.queue(ckpt_path, ema_ckpt_path, state_path, config_path)
        backup.wait()
        print(f"[HF] Backup finished: {backup.uploaded} uploaded, {backup.failures} failed")

    return ckpt_path


def _evaluate(
    model: SilkLM,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    max_batches: int = 0,
) -> float:
    """Evaluate model on validation set.

    max_batches > 0 limits the evaluation to the first N batches. The validation
    split is deterministic (shuffle=False), so every eval sees the same sample;
    this keeps frequent evals cheap on slow GPUs.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.inference_mode():
        for i, (xb, yb) in enumerate(val_loader):
            if max_batches and i >= max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            with autocast(device_type=device.type, dtype=_amp_dtype(device), enabled=(use_amp and device.type == "cuda")):
                _, loss = model(xb, yb)
                assert loss is not None

            total_loss += float(loss.item()) * xb.numel()
            total_tokens += xb.numel()

    model.train()
    return total_loss / total_tokens if total_tokens > 0 else float("inf")


def _save_checkpoint(
    model: SilkLM,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    state: TrainState,
    cfg: SilkModelConfig,
    path: Path,
    *,
    weights_only: bool = False,
) -> None:
    if weights_only:
        # Compact checkpoint: fp16 weights + state only. A 1B full checkpoint
        # with fp32 optimizer states is >6 GB, and two copies overflow Kaggle's
        # /kaggle/working disk. Adam restarts from scratch on resume (a small,
        # brief loss bump) but the trained knowledge is preserved.
        payload = {
            "config": cfg.to_dict(),
            "state_dict": {k: v.detach().to("cpu", torch.float16) for k, v in model.state_dict().items()},
            "train_state": state.to_dict(),
        }
    else:
        payload = {
            "config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "train_state": state.to_dict(),
        }
    torch.save(payload, path)
    # Keep a JSON copy of training state next to the checkpoint so --resume
    # works across sessions even if the run is interrupted.
    try:
        (path.parent / "train_state.json").write_text(
            json.dumps(state.to_dict(), indent=2), encoding="utf-8"
        )
    except Exception:
        pass


def _save_ema(ema: Optional[EMA], path: Path) -> None:
    if ema is None:
        return
    torch.save(ema.shadow, path)


def _prune_periodic_checkpoints(out_dir: Path, keep: int = 2) -> None:
    """Delete old periodic checkpoints so a long run cannot fill the disk.

    Each checkpoint is roughly model + optimizer state, so a 75M model costs
    ~0.9 GB. Keeping every one of them quickly exceeds Kaggle's output quota.
    """
    for pattern in ("silk_model_step*.pt", "silk_model_ema_step*.pt"):
        try:
            files = sorted(out_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
        except OSError:
            continue
        for old in files[:-keep] if keep > 0 else files:
            try:
                old.unlink()
            except OSError:
                pass


class HFBackup:
    """Mirror the newest checkpoints to a Hugging Face model repo.

    Notebook hosts such as Kaggle delete the working directory when a session
    ends, which loses training progress. Uploading every save means a run can
    always be resumed from the Hub on any machine.

    Only the newest version of each file name is uploaded, so slow uploads
    cannot build up a backlog while training continues.
    """

    def __init__(
        self,
        repo_id: str,
        token: Optional[str] = None,
        private: bool = False,
    ) -> None:
        self.repo_id = repo_id
        self.api: Any = None
        self.uploaded = 0
        self.failures = 0
        self._latest: Dict[str, Path] = {}
        self._cv = threading.Condition()

        try:
            from huggingface_hub import HfApi
        except ImportError:
            print(
                "[HF] Backup disabled: huggingface_hub is not installed. "
                "Run: pip install huggingface_hub"
            )
            return

        try:
            self.api = HfApi(token=token)
            self.api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
            print(f"[HF] Backup enabled -> https://huggingface.co/{repo_id}")
        except Exception as exc:
            print(f"[HF] Backup disabled ({exc})")
            self.api = None
            return

        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def enabled(self) -> bool:
        return self.api is not None

    def queue(self, *paths: Path) -> None:
        """Request an upload; a queued file is replaced by its newer version."""
        if not self.enabled:
            return
        with self._cv:
            for path in paths:
                if path.is_file() and path.stat().st_size > 0:
                    self._latest[path.name] = path
            self._cv.notify()

    def wait(self, timeout: float = 1800.0) -> None:
        """Block until queued uploads finish (used before the process exits)."""
        if not self.enabled:
            return
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._cv:
                if not self._latest:
                    return
            time.sleep(1.0)

    def _worker(self) -> None:
        while True:
            with self._cv:
                while not self._latest:
                    self._cv.wait()
                name, path = next(iter(self._latest.items()))
                del self._latest[name]
            try:
                self.api.upload_file(
                    path_or_fileobj=str(path),
                    path_in_repo=name,
                    repo_id=self.repo_id,
                    repo_type="model",
                )
                self.uploaded += 1
                print(f"[HF] Uploaded {name}")
            except Exception as exc:
                self.failures += 1
                print(f"[HF] Upload failed for {name}: {exc}")


# ═══════════════════════════════════════════════════════════════════════
# CLI ENTRY
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Advanced SilkLM Training")
    parser.add_argument("data", nargs="?", default=".", help="Path to training data file or directory (unused with --tokens)")
    parser.add_argument("--out-dir", default="silk_data", help="Output directory")
    parser.add_argument("--preset", default="small", choices=list(MODEL_PRESETS.keys()))
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (BPE). Default: byte tokenizer")
    parser.add_argument("--tokens", default=None, help="Pre-tokenized uint16 .bin shard(s); comma-separated for several parts")
    parser.add_argument("--val-tokens", default=None, help="Optional pre-tokenized validation shard")
    parser.add_argument(
        "--mix-tokens",
        default=None,
        help="Optional extra pre-tokenized shard mixed into training (keeps pretrain knowledge alive during SFT)",
    )
    parser.add_argument(
        "--mix-ratio",
        type=float,
        default=0.0,
        help="Fraction of training blocks drawn from --mix-tokens, e.g. 0.1 for 10%%",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5000,
        help="Optimizer updates (each = grad-accum micro-batches); tokens = steps*batch*grad-accum*block",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument(
        "--rope-yarn-factor",
        type=float,
        default=0.0,
        help="Enable YaRN RoPE scaling with this factor (>1) when extending context",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument(
        "--lr-scale",
        type=float,
        default=1.0,
        help="Multiply LR and MinLR by this factor (throttle a resumed schedule, e.g. 0.6)",
    )
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument(
        "--eval-batches",
        type=int,
        default=200,
        help="Max validation batches per eval (0 = all; keeps frequent evals fast)",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--no-ema", action="store_true", help="Disable EMA (saves ~2x model memory for 1B runs)")
    parser.add_argument("--optim", choices=["adamw", "adamw8bit"], default="adamw",
                        help="adamw8bit keeps optimizer state small (needed for 1B on 16GB)")
    parser.add_argument("--grad-checkpoint", action="store_true",
                        help="Recompute activations in backward pass (big memory saving, ~30%% slower)")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--lr-schedule", choices=["cosine", "wsd"], default="cosine")
    parser.add_argument("--stable-steps", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reset-best",
        action="store_true",
        help="On resume, ignore the checkpoint's best val loss (use when switching to a new corpus)",
    )
    parser.add_argument("--compile", action="store_true")
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="Hugging Face repo id to back checkpoints up to, e.g. user/silk-model",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Hugging Face token (defaults to the HF_TOKEN environment variable)",
    )
    parser.add_argument(
        "--max-hours",
        type=float,
        default=0.0,
        help="Stop cleanly (save + exit) after this many wall-clock hours (0 = no limit)",
    )

    args = parser.parse_args()

    ckpt = train_silk_model_advanced(
        Path(args.data),
        Path(args.out_dir),
        preset=args.preset,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        block_size=args.block_size,
        rope_yarn_factor=args.rope_yarn_factor,
        lr=args.lr,
        min_lr=args.min_lr,
        lr_scale=args.lr_scale,
        warmup_steps=args.warmup,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        log_every=args.log_every,
        save_every=args.save_every,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        stride=args.stride,
        ema_decay=args.ema_decay,
        use_amp=not args.no_amp,
        lr_schedule=args.lr_schedule,
        stable_steps=args.stable_steps,
        resume=args.resume,
        reset_best=args.reset_best,
        compile_model=args.compile,
        hf_repo=args.hf_repo,
        hf_token=args.hf_token or os.environ.get("HF_TOKEN"),
        max_hours=args.max_hours,
        tokenizer_path=args.tokenizer,
        tokens_path=(args.tokens.split(",") if args.tokens and "," in args.tokens else args.tokens),
        val_tokens_path=args.val_tokens,
        mix_tokens_path=args.mix_tokens,
        mix_ratio=args.mix_ratio,
        optim=args.optim,
        use_ema=not args.no_ema,
        grad_checkpoint=args.grad_checkpoint,
    )
    print(f"\n[Done] Best checkpoint: {ckpt}")