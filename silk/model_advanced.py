"""SilkLM Advanced: Enhanced decoder-only Transformer with modern optimizations.

Features:
- RoPE with YaRN scaling for longer context
- Flash Attention 2 (when available) + manual SDPA fallback
- Sliding Window Attention for efficient long-context
- QK Normalization for training stability
- Parallel Attention + MLP (PaLM/GPT-J style)
- SwiGLU with configurable hidden multiplier
- RMSNorm with optional bias
- Weight tying + output projection scaling
- Gradient checkpointing support
- ALiBi positional bias option
- Mixture of Experts (MoE) scaffold
- LLaMA-style weight initialization
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from silk.tokenizer import ByteTokenizer


# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION PRESETS — PUSHING CPU LIMITS
# ═══════════════════════════════════════════════════════════════════════

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    # ~1.8M params — tiny, fast, for testing
    "nano": {
        "block_size": 128, "n_layer": 4, "n_head": 4, "n_kv_head": 2, "n_embd": 192,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 128,
    },
    # ~13M params — fits 8GB RAM, reasonable quality
    "small": {
        "block_size": 256, "n_layer": 6, "n_head": 6, "n_kv_head": 2, "n_embd": 384,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 256,
    },
    # ~42M params — needs 16-24GB RAM, much better
    "medium": {
        "block_size": 512, "n_layer": 8, "n_head": 8, "n_kv_head": 4, "n_embd": 512,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 512,
    },
    # ~85M params — pushes 32GB RAM, best CPU quality
    "cpu-large": {
        "block_size": 1024, "n_layer": 12, "n_head": 12, "n_kv_head": 4, "n_embd": 768,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 1024,
    },
    # ~320M+ params — GPU only
    "large": {
        "block_size": 2048, "n_layer": 24, "n_head": 16, "n_kv_head": 4, "n_embd": 1024,
        "hidden_mult": 8/3, "attn_type": "flash2", "window_size": 2048,
    },
    # ~300M params with a 16k BPE vocab (Stage 4) — T4 / 16GB GPU
    "silk-300m": {
        "block_size": 1024, "n_layer": 20, "n_head": 18, "n_kv_head": 6, "n_embd": 1152,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 1024,
    },
    # ~590M params with the 16k BPE — the Stage-6 step up from 300M.
    # Deep (32 layers) rather than wide: at small scale, depth helps reasoning
    # per parameter, and the width stays a multiple-friendly 1280.
    "silk-600m": {
        "block_size": 1024, "n_layer": 32, "n_head": 16, "n_kv_head": 4, "n_embd": 1280,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 1024,
        "gradient_checkpointing": True,
    },
    # ~585M params with the 16k BPE — a pure depth up-scale of silk-300m:
    # identical 1152-wide blocks, 20 -> 40 layers. silk/upscale.py copies a
    # trained 300M checkpoint into this shape, which is much cheaper than
    # training a 600M model from scratch on free T4 hours.
    "silk-600m-up": {
        "block_size": 1024, "n_layer": 40, "n_head": 18, "n_kv_head": 6, "n_embd": 1152,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 1024,
        "gradient_checkpointing": True,
    },
    # ~1B params with a 16k BPE vocab — needs 8-bit Adam + gradient checkpointing
    "silk-1b": {
        "block_size": 1024, "n_layer": 22, "n_head": 32, "n_kv_head": 8, "n_embd": 2048,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 1024,
        "gradient_checkpointing": True,
    },
    # MoE variant — ~13M active, ~52M total (CPU feasible)
    "small-moe": {
        "block_size": 256, "n_layer": 6, "n_head": 6, "n_kv_head": 2, "n_embd": 384,
        "hidden_mult": 8/3, "attn_type": "sdpa", "window_size": 256,
        "moe": {"num_experts": 4, "num_experts_per_tok": 2},
    },
}


# ═══════════════════════════════════════════════════════════════════════
# CONFIG DATACLASS
# ═══════════════════════════════════════════════════════════════════════

@dataclass(slots=True)
class SilkModelConfig:
    """Advanced architecture hyperparameters for SilkLM."""

    vocab_size: int = ByteTokenizer.VOCAB_SIZE
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2
    n_embd: int = 384
    dropout: float = 0.0  # 0 for modern models, use dropout in attention only
    hidden_mult: float = 8/3
    bias: bool = False           # No bias in Linear layers (LLaMA style)
    norm_eps: float = 1e-5
    rope_base: float = 10000.0
    rope_scaling: Optional[dict] = None  # YaRN config: {"type": "yarn", "factor": 2.0}
    attn_type: Literal["sdpa", "flash2", "windowed"] = "sdpa"
    window_size: int = 256       # For sliding window attention
    qk_norm: bool = True         # QK normalization for stability
    parallel_block: bool = True  # Parallel Attention + MLP (PaLM style)
    gradient_checkpointing: bool = False
    moe: Optional[dict] = None   # {"num_experts": 4, "num_experts_per_tok": 2}
    alibi: bool = False          # Use ALiBi instead of RoPE

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> SilkModelConfig:
        if preset not in MODEL_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}. Choose from: {', '.join(MODEL_PRESETS)}")
        params: dict[str, Any] = dict(MODEL_PRESETS[preset])
        # Handle nested dicts (moe)
        for k, v in overrides.items():
            if v is not None:
                params[k] = v
        return cls(**params)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        return self.n_embd // self.n_head

    @property
    def hidden_size(self) -> int:
        return int(self.hidden_mult * self.n_embd)


# ═══════════════════════════════════════════════════════════════════════
# ROPE WITH YaRN SCALING
# ═══════════════════════════════════════════════════════════════════════

def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
    scaling: Optional[dict] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build RoPE cache with optional YaRN (Yet another RoPE extensioN) scaling."""
    if scaling and scaling.get("type") == "yarn":
        factor = scaling.get("factor", 1.0)
        base = base * factor ** (head_dim / (head_dim - 2))

    theta = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, theta)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos_b - x2 * sin_b, x1 * sin_b + x2 * cos_b], dim=-1)


# ═══════════════════════════════════════════════════════════════════════
# ALiBi POSITIONAL BIAS (ALTERNATIVE TO ROPE)
# ═══════════════════════════════════════════════════════════════════════

def _build_alibi_bias(n_head: int, seq_len: int, device: torch.device) -> torch.Tensor:
    """ALiBi (Attention with Linear Biases) — no positional embeddings needed."""
    # Slopes: 2^(-8/n_head), 2^(-16/n_head), ..., 2^(-8)
    slopes = torch.tensor([2 ** (-8 * (i + 1) / n_head) for i in range(n_head)], device=device)
    # Position differences
    pos = torch.arange(seq_len, device=device)
    rel_pos = pos.unsqueeze(0) - pos.unsqueeze(1)  # [seq_len, seq_len]
    rel_pos = rel_pos.unsqueeze(0)  # [1, seq_len, seq_len]
    # Bias: -slope * |rel_pos|
    bias = -slopes.view(n_head, 1, 1) * rel_pos.abs()  # [n_head, seq_len, seq_len]
    # Causal mask
    causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    bias.masked_fill_(causal_mask.unsqueeze(0), float("-inf"))
    return bias  # [n_head, seq_len, seq_len]


# ═══════════════════════════════════════════════════════════════════════
# RMSNorm WITH OPTIONAL BIAS
# ═══════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (LLaMA style)."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        out = norm * self.weight
        if self.bias is not None:
            out = out + self.bias
        return out


# ═══════════════════════════════════════════════════════════════════════
# SwiGLU WITH CONFIGURABLE MULTIPLIER
# ═══════════════════════════════════════════════════════════════════════

class SwiGLU(nn.Module):
    """SwiGLU feed-forward network with configurable hidden multiplier."""

    def __init__(self, dim: int, hidden_mult: float, dropout: float, bias: bool = False) -> None:
        super().__init__()
        hidden = int(hidden_mult * dim)
        # Round hidden to multiple of 256 for efficiency (optional)
        hidden = ((hidden + 255) // 256) * 256
        self.w_gate = nn.Linear(dim, hidden, bias=bias)
        self.w_up = nn.Linear(dim, hidden, bias=bias)
        self.w_down = nn.Linear(hidden, dim, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


# ═══════════════════════════════════════════════════════════════════════
# MoE LAYER (SPARSE MIXTURE OF EXPERTS)
# ═══════════════════════════════════════════════════════════════════════

class MoELayer(nn.Module):
    """Sparse Mixture of Experts with top-k routing."""

    def __init__(
        self,
        dim: int,
        hidden_mult: float,
        dropout: float,
        num_experts: int,
        num_experts_per_tok: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        hidden = int(hidden_mult * dim)
        hidden = ((hidden + 255) // 256) * 256

        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, hidden, bias=bias),
                nn.SiLU(),
                nn.Linear(hidden, dim, bias=bias),
                nn.Dropout(dropout),
            ) for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        x_flat = x.view(-1, dim)  # [B*T, D]

        # Router logits
        logits = self.gate(x_flat)  # [B*T, E]
        # Top-k routing
        topk_logits, topk_indices = logits.topk(self.num_experts_per_tok, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)  # [B*T, k]

        # Dispatch to experts
        out = torch.zeros_like(x_flat)
        for i in range(self.num_experts_per_tok):
            expert_idx = topk_indices[:, i]  # [B*T]
            weight = topk_weights[:, i:i+1]  # [B*T, 1]
            # Process each expert's assigned tokens
            for e in range(self.num_experts):
                mask = (expert_idx == e)
                if mask.any():
                    out[mask] += weight[mask] * self.experts[e](x_flat[mask])

        return out.view(bsz, seq_len, dim)


# ═══════════════════════════════════════════════════════════════════════
# CAUSAL SELF-ATTENTION (MULTIPLE VARIANTS)
# ═══════════════════════════════════════════════════════════════════════

class CausalSelfAttention(nn.Module):
    """Multi-head / Grouped-Query causal self-attention with multiple variants."""

    def __init__(self, cfg: SilkModelConfig) -> None:
        super().__init__()
        if cfg.n_embd % cfg.n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if cfg.n_head % cfg.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")

        self.cfg = cfg
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.kv_repeat = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.head_dim
        if self.head_dim % 2 != 0 and not cfg.alibi:
            raise ValueError("head_dim must be even for RoPE")

        # Projections
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_head * self.head_dim, bias=cfg.bias)
        self.k_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.v_proj = nn.Linear(cfg.n_embd, cfg.n_kv_head * self.head_dim, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)

        # QK Normalization (helps with training stability, especially at scale)
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
        else:
            self.q_norm = self.k_norm = None

        self.attn_dropout = cfg.dropout
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Flash Attention 2 availability check
        self._has_flash2 = hasattr(F, "scaled_dot_product_attention") and cfg.attn_type == "flash2"

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.size()

        # Projections
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        # QK Norm
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # RoPE
        if not self.cfg.alibi and cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Repeat KV for GQA
        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        # Attention
        if self.cfg.attn_type == "windowed" and self.cfg.window_size < seq_len:
            # Sliding window attention
            y = self._windowed_attention(q, k, v, seq_len)
        elif self.cfg.alibi and alibi_bias is not None:
            # ALiBi: add bias to attention scores
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=alibi_bias,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,  # ALiBi bias already includes causal mask
            )
        else:
            # Standard SDPA / Flash Attention 2
            y = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.attn_dropout if self.training else 0.0,
            )

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.resid_drop(self.proj(y))

    def _windowed_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seq_len: int
    ) -> torch.Tensor:
        """Sliding window attention for long sequences."""
        w = self.cfg.window_size
        # Create windowed causal mask
        mask = torch.full((seq_len, seq_len), float("-inf"), device=q.device)
        for i in range(seq_len):
            start = max(0, i - w + 1)
            mask[i, start:i+1] = 0
        mask = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, T, T]

        return F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False,
        )


# ═══════════════════════════════════════════════════════════════════════
# TRANSFORMER BLOCK (PARALLEL OR SEQUENTIAL)
# ═══════════════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: parallel Attention + MLP (PaLM) or sequential."""

    def __init__(self, cfg: SilkModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx

        self.norm1 = RMSNorm(cfg.n_embd, eps=cfg.norm_eps, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)

        # MoE or standard MLP
        if cfg.moe:
            self.norm2 = RMSNorm(cfg.n_embd, eps=cfg.norm_eps, bias=cfg.bias)
            self.mlp = MoELayer(
                dim=cfg.n_embd,
                hidden_mult=cfg.hidden_mult,
                dropout=cfg.dropout,
                num_experts=cfg.moe["num_experts"],
                num_experts_per_tok=cfg.moe["num_experts_per_tok"],
                bias=cfg.bias,
            )
        else:
            if cfg.parallel_block:
                # Parallel: single norm for both branches
                self.norm2 = None
                self.mlp = SwiGLU(cfg.n_embd, cfg.hidden_mult, cfg.dropout, cfg.bias)
            else:
                # Sequential: separate norms (standard)
                self.norm2 = RMSNorm(cfg.n_embd, eps=cfg.norm_eps, bias=cfg.bias)
                self.mlp = SwiGLU(cfg.n_embd, cfg.hidden_mult, cfg.dropout, cfg.bias)

        # Gradient checkpointing
        self.gradient_checkpointing = cfg.gradient_checkpointing

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        alibi_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, cos, sin, alibi_bias, use_reentrant=False
            )
        return self._forward(x, cos, sin, alibi_bias)

    def _forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        alibi_bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.cfg.parallel_block:
            # PaLM-style parallel: norm -> (attn + mlp) -> add
            normed = self.norm1(x)
            attn_out = self.attn(normed, cos, sin, alibi_bias)
            mlp_out = self.mlp(normed)
            x = x + attn_out + mlp_out
        else:
            # Standard sequential: norm -> attn -> add -> norm -> mlp -> add
            x = x + self.attn(self.norm1(x), cos, sin, alibi_bias)
            x = x + self.mlp(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════════════════
# SilkLM MAIN MODEL
# ═══════════════════════════════════════════════════════════════════════

class SilkLM(nn.Module):
    """Advanced decoder-only Transformer language model for SILK."""

    def __init__(self, cfg: SilkModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layer)
        ])

        self.norm_f = RMSNorm(cfg.n_embd, eps=cfg.norm_eps, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

        # Weight tying
        self.tok_emb.weight = self.lm_head.weight

        # Output projection scaling (helps with logit magnitude at scale)
        self.logit_scale = nn.Parameter(torch.ones(1))

        # Initialize weights
        self.apply(self._init_weights)

        # Report parameter count
        self._param_count = sum(p.numel() for p in self.parameters())

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """LLaMA-style initialization."""
        if isinstance(module, nn.Linear):
            # Scaled initialization: std = 0.02 / sqrt(2 * n_layer) for residual layers
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.size()
        if seq_len > self.cfg.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.cfg.block_size}")

        device = idx.device
        head_dim = self.cfg.head_dim

        # Build positional caches
        if self.cfg.alibi:
            cos = sin = None
            alibi_bias = _build_alibi_bias(self.cfg.n_head, seq_len, device)
        else:
            cos, sin = _build_rope_cache(
                seq_len, head_dim, device,
                base=self.cfg.rope_base,
                scaling=self.cfg.rope_scaling,
            )
            alibi_bias = None

        x = self.drop(self.tok_emb(idx))

        for block in self.blocks:
            x = block(x, cos, sin, alibi_bias)

        x = self.norm_f(x)
        logits = self.lm_head(x) * self.logit_scale

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.inference_mode()
    def generate_tokens(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Autoregressive generation with top-k, top-p, and repetition penalty."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            # Repetition penalty
            if repetition_penalty != 1.0:
                for i in range(idx.size(0)):
                    for token_id in set(idx[i].tolist()):
                        logits[i, token_id] /= repetition_penalty

            # Top-k
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")

            # Top-p (nucleus sampling)
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float("Inf")

            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)

            if int(next_tok.item()) == (eos_id if eos_id is not None else ByteTokenizer.EOS_ID):
                break
        return idx

    @property
    def param_count(self) -> int:
        return self._param_count


# ═══════════════════════════════════════════════════════════════════════
# FACTORY FUNCTION
# ═══════════════════════════════════════════════════════════════════════

def create_silk_lm(preset: str = "small", **overrides) -> SilkLM:
    """Factory to create SilkLM from preset."""
    cfg = SilkModelConfig.from_preset(preset, **overrides)
    return SilkLM(cfg)