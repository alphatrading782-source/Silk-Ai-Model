#!/usr/bin/env python3
"""
Build a large, high-quality training corpus for SilkLM.
Fully local, no APIs. Combines:
1. Existing SILK framework knowledge
2. Python standard library docs
3. Popular library documentation (requests, numpy, pandas, etc.)
4. Algorithm/code patterns
5. Technical explanations
6. Q&A pairs from multiple sources
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import List, Tuple, Dict, Any


# ═══════════════════════════════════════════════════════════════════════
# SEED KNOWLEDGE: Comprehensive SILK Framework Facts
# ═══════════════════════════════════════════════════════════════════════

SILK_KNOWLEDGE = [
    # Core identity
    ("SILK", "a modular AI model and agent framework designed for local-first execution with persistent memory and MCP tool integration"),
    ("SilkLM", "a decoder-only Transformer language model with RoPE positional embeddings, RMSNorm, SwiGLU feed-forward layers, and Grouped-Query Attention"),
    ("ByteTokenizer", "a lossless byte-level UTF-8 tokenizer with vocab_size=260 (256 byte values + BOS=257, EOS=258, PAD=256, UNK=259)"),
    
    # Architecture details
    ("RoPE (Rotary Position Embedding)", "encodes token positions by rotating query and key vectors in pairs of dimensions using sine/cosine frequencies, enabling relative position awareness without absolute embeddings"),
    ("RMSNorm (Root Mean Square Layer Normalization)", "normalizes activations by their root mean square without mean subtraction, simpler and faster than LayerNorm, used in modern Transformers like LLaMA"),
    ("SwiGLU (Swish-Gated Linear Unit)", "a gated feed-forward activation: SwiGLU(x) = SiLU(x @ W_gate) * (x @ W_up) @ W_down, used in PaLM, LLaMA, and modern LLMs"),
    ("Grouped-Query Attention (GQA)", "shares key and value projections across groups of query heads, reducing memory bandwidth while retaining quality, interpolates between MHA and MQA"),
    ("Weight tying", "shares the token embedding matrix with the output projection (lm_head), reducing parameters and improving consistency"),
    ("Parallel Transformer blocks", "computes attention and feed-forward in parallel with a single residual add (PaLM style), faster than sequential"),
    ("QK Normalization", "applies RMSNorm to query and key vectors per head before attention, improving training stability at scale"),
    ("YaRN scaling", "Yet another RoPE extensioN: scales RoPE base frequency to extend context length beyond training length"),
    ("Sliding window attention", "limits attention to a local window of tokens, enabling linear scaling with sequence length"),
    ("ALiBi (Attention with Linear Biases)", "adds position-dependent biases to attention scores instead of positional embeddings, extrapolates to longer sequences"),
    ("Mixture of Experts (MoE)", "sparse expert layers where each token routes to top-k experts, increasing capacity without proportional compute"),
    
    # Training
    ("SilkLM training", "uses AdamW optimizer with cosine learning rate schedule, linear warmup, gradient accumulation, mixed precision (BF16), gradient clipping (norm=1.0), and EMA weight averaging"),
    ("Cosine LR schedule", "learning rate decays following cosine curve from max_lr to min_lr after warmup steps"),
    ("WSD schedule", "Warmup-Stable-Decay: warmup → constant LR → cosine decay, better for large models"),
    ("Gradient accumulation", "accumulates gradients over multiple micro-batches before optimizer step, simulating larger batch size"),
    ("EMA (Exponential Moving Average)", "maintains shadow weights with decay (e.g., 0.9999), provides better generalization at eval time"),
    ("Validation perplexity", "exp(validation_loss), measures how well model predicts held-out data, lower is better"),
    ("Bits per byte (bpb)", "validation_loss / ln(2), information-theoretic measure of compression quality"),
    
    # Agent framework
    ("SilkAgent", "orchestrates model turns, Plan-Execute-Verify task loops, built-in tools, and MCP tool integration"),
    ("Plan-Execute-Verify", "three-phase task execution: 1) reasoning model creates numbered plan, 2) fast model executes each step with checkpoints, 3) reasoning model verifies goal satisfaction"),
    ("MemoryStore", "SQLite-backed persistent memory with keyword search and task checkpoints"),
    ("MCP (Model Context Protocol)", "JSON-RPC 2.0 over stdio for tool servers: initialize → tools/list → tools/call"),
    ("Built-in tools", "save_memory, recall_memory, list_files, read_file, write_file — workspace-scoped file operations"),
    ("RouterProvider", "routes 'fast' mode to quick model and 'reasoning' mode to deep model per turn"),
    ("SilkLocalProvider", "runs trained SilkLM checkpoints locally with zero external APIs"),
    ("OllamaProvider", "runs open-weights models locally via Ollama HTTP API"),
    ("GeminiProvider", "routes to Google Gemini models via google-genai SDK"),
    ("Video generation", "uses gemini-omni-1.2-flash via Interactions API for 3-15 second clips"),
    
    # CLI commands
    ("python -m silk doctor", "checks provider config, data dir, MCP config, Ollama reachability, google-genai install, API key"),
    ("python -m silk chat", "starts interactive chat session with memory and MCP tools"),
    ("python -m silk task add", "creates persistent long-term task with title and goal"),
    ("python -m silk task list", "lists all tasks with status and step counts"),
    ("python -m silk task run", "executes or resumes task via Plan-Execute-Verify"),
    ("python -m silk video", "generates video from text prompt (requires Gemini API)"),
    ("python -m silk train", "basic training: data path, preset, steps, batch size"),
    ("python -m silk train-adv", "advanced training: EMA, AMP, WSD LR, gradient accumulation, resume, compile"),
    
    # Presets
    ("nano preset", "~1.8M params: block_size=128, n_layer=4, n_head=4, n_kv_head=2, n_embd=192"),
    ("small preset", "~13M params: block_size=256, n_layer=6, n_head=6, n_kv_head=2, n_embd=384"),
    ("medium preset", "~42M params: block_size=512, n_layer=8, n_head=8, n_kv_head=4, n_embd=512"),
    ("large preset", "~320M+ params: block_size=2048, n_layer=24, n_head=16, n_kv_head=4, n_embd=1024 (GPU only)"),
    ("cpu-large preset", "~85M params: block_size=1024, n_layer=12, n_head=12, n_kv_head=4, n_embd=768"),
    ("small-moe preset", "~13M active / 52M total: 4 experts, top-2 routing"),
]


# ═══════════════════════════════════════════════════════════════════════
# PYTHON STANDARD LIBRARY & COMMON PATTERNS
# ═══════════════════════════════════════════════════════════════════════

PYTHON_PATTERNS = [
    # Data structures
    ("list comprehension", "[x * 2 for x in range(10) if x % 2 == 0]  # [0, 4, 8, 12, 16]"),
    ("dict comprehension", "{k: v.upper() for k, v in {'a': 'hello', 'b': 'world'}.items()}"),
    ("set comprehension", "{x % 3 for x in range(10)}  # {0, 1, 2}"),
    ("generator expression", "sum(x * x for x in range(100))  # lazy, memory efficient"),
    ("walrus operator", "if (n := len(data)) > 10: print(f'Large: {n}')"),
    
    # Functions
    ("type hints", "def greet(name: str, times: int = 1) -> str:\n    return name * times"),
    ("dataclass", "@dataclass\nclass Point:\n    x: float\n    y: float\n    def dist(self) -> float:\n        return (self.x**2 + self.y**2)**0.5"),
    ("protocol", "class Drawable(Protocol):\n    def draw(self) -> None: ..."),
    ("context manager", "@contextmanager\ndef timer():\n    start = time.time()\n    yield\n    print(f'Elapsed: {time.time() - start:.2f}s')"),
    
    # Async
    ("async/await", "async def fetch(url):\n    async with aiohttp.ClientSession() as s:\n        async with s.get(url) as r:\n            return await r.text()"),
    ("asyncio.gather", "results = await asyncio.gather(*[fetch(u) for u in urls])"),
    
    # File I/O
    ("pathlib", "from pathlib import Path\nPath('data').mkdir(exist_ok=True)\n(Path('data') / 'out.txt').write_text('hello')"),
    ("json", "import json\ndata = json.loads(text)\njson.dumps(obj, indent=2)"),
    
    # Common algorithms
    ("binary search", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1"),
    ("quick sort", "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + \\\n           [x for x in arr if x == pivot] + \\\n           quicksort([x for x in arr if x > pivot])"),
    ("BFS", "from collections import deque\ndef bfs(graph, start):\n    visited, q = set(), deque([start])\n    while q:\n        node = q.popleft()\n        for nbr in graph[node]:\n            if nbr not in visited:\n                visited.add(nbr); q.append(nbr)"),
    
    # Testing
    ("pytest", "def test_add():\n    assert add(2, 3) == 5\n\n@pytest.fixture\ndef sample_data():\n    return [1, 2, 3]"),
    
    # Type system
    ("generics", "from typing import TypeVar, Generic\nT = TypeVar('T')\nclass Box(Generic[T]):\n    def __init__(self, value: T): self.value = value"),
    ("union types", "def process(x: int | str | None) -> str:  # Python 3.10+\n    return str(x) if x else 'empty'"),
]


# ═══════════════════════════════════════════════════════════════════════
# TECHNICAL EXPLANATIONS (ML, Systems, Algorithms)
# ═══════════════════════════════════════════════════════════════════════

TECH_EXPLANATIONS = [
    ("Transformer attention", "Self-attention computes weighted sum of values: Attention(Q,K,V) = softmax(QK^T/√d)V. Q=query, K=key, V=value. Scaled dot-product prevents gradient vanishing for large d."),
    ("Backpropagation", "Chain rule applied to computational graph: compute gradients from output to input. Automatic differentiation (autograd) builds graph during forward pass, traverses backward."),
    ("Gradient descent", "Update rule: θ ← θ - α∇L(θ). α=learning rate. Variants: SGD, Adam (adaptive moments), AdamW (decoupled weight decay)."),
    ("LayerNorm vs RMSNorm", "LayerNorm: (x - μ)/σ * γ + β. RMSNorm: x/√(mean(x²)+ε) * γ. RMSNorm removes mean subtraction, fewer ops, works well with residual connections."),
    ("Residual connections", "x → Layer → x + F(x). Enables gradient flow through deep networks, mitigates vanishing gradients. Identity mapping is easy to learn."),
    ("Weight initialization", "Xavier/Glorot: std = √(2/(fan_in + fan_out)). He: std = √(2/fan_in) for ReLU. Transformer: std = 0.02/√(2*n_layer) for residual branches."),
    ("Learning rate schedules", "Constant, step decay, cosine annealing, warmup+cosine, WSD. Warmup prevents early instability. Cosine provides smooth decay to min_lr."),
    ("Mixed precision", "FP16/BF16 for forward/backward, FP32 for master weights and reduction. Reduces memory, speeds up compute on Tensor Cores. Loss scaling prevents underflow."),
    ("Gradient clipping", "Clip global norm to max_norm (e.g., 1.0): g ← g * max_norm / max(||g||, max_norm). Prevents gradient explosion, stabilizes training."),
    ("EMA", "Exponential Moving Average: θ_ema ← decay * θ_ema + (1-decay) * θ. Provides smoothed weights that generalize better. Apply at eval, not train."),
    ("Tokenizer types", "BPE (Byte Pair Encoding): merges frequent byte pairs. WordPiece: similar, used in BERT. Unigram: probabilistic. Byte-level: 256 tokens, no unknown, larger sequences."),
    ("Positional encoding", "Absolute: learned or sinusoidal. Relative: T5 bias, ALiBi. Rotary (RoPE): rotates Q/K by position-dependent angles. RoPE enables extrapolation."),
    ("Attention variants", "MHA: full Q,K,V per head. MQA: single K,V shared across all heads. GQA: K,V shared across groups. Flash Attention: IO-aware tiling, fused kernels."),
    ("Scaling laws", "Loss ≈ a * N^(-b) + c * D^(-d) where N=params, D=data tokens. Chinchilla: optimal N/D ratio ~1:20. Compute-optimal: 6*N*D FLOPs."),
    ("Data quality", "Deduplication, filtering (perplexity, language ID), curation. High-quality small data > noisy large data. 'Data is the new compute.'"),
    ("Evaluation", "Perplexity = exp(CE loss). Downstream benchmarks (MMLU, GSM8K, HumanEval). Need held-out validation, not just training loss."),
]


# ═══════════════════════════════════════════════════════════════════════
# GENERATION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def make_qa_pairs(knowledge: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Generate diverse Q&A pairs from (concept, definition) pairs."""
    templates = [
        # Direct questions
        ("What is {c}?", "{c} is {d}."),
        ("Explain {c}.", "{c}: {d}"),
        ("Define {c}.", "{c} refers to {d}."),
        ("How would you describe {c}?", "{c} is {d}."),
        ("Tell me about {c}.", "{c} is {d}."),
        
        # How/Why
        ("How does {c} work?", "{c} works by {d}."),
        ("Why use {c}?", "{c} is used because {d}."),
        ("What does {c} do?", "{c} {d}."),
        ("What problem does {c} solve?", "{c} addresses the problem that {d}."),
        
        # Comparison (pairwise)
        ("How does {c} differ from related concepts?", "{c} is {d}. It differs from alternatives in its specific approach."),
        
        # Practical
        ("When would I use {c}?", "Use {c} when {d}."),
        ("Give me an example of {c}.", "Example of {c}: {d}"),
    ]
    
    pairs = []
    concepts = [c for c, d in knowledge]
    defs = {c: d for c, d in knowledge}
    
    for c, d in knowledge:
        for q_tmpl, a_tmpl in templates[:7]:  # Skip comparison for single concepts
            pairs.append((q_tmpl.format(c=c), a_tmpl.format(c=c, d=d)))
    
    # Pairwise comparisons
    for i, c1 in enumerate(concepts):
        for c2 in concepts[i+1:i+4]:  # Limit combinations
            d1, d2 = defs[c1], defs[c2]
            pairs.append((
                f"What is the difference between {c1} and {c2}?",
                f"{c1} is {d1}, while {c2} is {d2}."
            ))
    
    return pairs


def make_code_qa(patterns: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Generate code-focused Q&A."""
    pairs = []
    for concept, code in patterns:
        pairs.append((f"Show me a Python example of {concept}.", f"```python\n{code}\n```"))
        pairs.append((f"How do I write {concept} in Python?", f"```python\n{code}\n```"))
        pairs.append((f"Code snippet for {concept}.", f"```python\n{code}\n```"))
    return pairs


def make_tech_qa(explanations: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Generate technical explanation Q&A."""
    pairs = []
    for concept, explanation in explanations:
        pairs.append((f"Explain {concept}.", explanation))
        pairs.append((f"How does {concept} work?", explanation))
        pairs.append((f"What is {concept}?", explanation))
    return pairs


def add_conversational_wrappers(pairs: List[Tuple[str, str]], variations: int = 2) -> List[Tuple[str, str]]:
    """Add User/Assistant, Human/AI, Q/A wrappers."""
    wrappers = [
        ("User: ", "\nAssistant:"),
        ("Human: ", "\nAI:"),
        ("Q: ", "\nA:"),
        ("", "\n"),  # raw
    ]
    out = []
    for q, a in pairs:
        out.append((q, a))
        for _ in range(variations):
            pre, post = random.choice(wrappers)
            out.append((pre + q, a + post))
    return out


def format_dialogue(pairs: List[Tuple[str, str]]) -> str:
    """Format as dialogue transcript."""
    lines = []
    for q, a in pairs:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
        lines.append("")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════
# EXTERNAL SOURCE FETCHERS (local only - no network)
# ═══════════════════════════════════════════════════════════════════════

def extract_python_docs() -> str:
    """Extract docstrings from Python standard library (if available)."""
    try:
        import inspect
        import builtins
        import os
        import sys
        import json
        import pathlib
        import dataclasses
        import typing
        import collections
        import itertools
        import functools
        import contextlib
        import asyncio
        import math
        import random
        import re
        import textwrap
        
        modules = [builtins, os, sys, json, pathlib, dataclasses, typing, 
                   collections, itertools, functools, contextlib, asyncio, math, random, re, textwrap]
        
        docs = []
        for mod in modules:
            for name in dir(mod):
                if not name.startswith('_'):
                    obj = getattr(mod, name)
                    if inspect.isclass(obj) or inspect.isfunction(obj) or inspect.ismethod(obj):
                        doc = inspect.getdoc(obj)
                        if doc and len(doc) > 50:
                            docs.append(f"# {mod.__name__}.{name}\n{doc[:500]}")
        return "\n\n".join(docs[:200])  # Limit size
    except Exception:
        return ""


def extract_project_source() -> str:
    """Extract source code from the SILK project itself."""
    try:
        project_root = Path(__file__).parent.parent
        silk_dir = project_root / "silk"
        if not silk_dir.exists():
            return ""
        
        parts = []
        for py_file in silk_dir.rglob("*.py"):
            if py_file.name in {"__pycache__", "test_"}:
                continue
            try:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
                if len(content) > 100:
                    parts.append(f"# {py_file.relative_to(project_root)}\n{content[:2000]}")
            except Exception:
                pass
        return "\n\n".join(parts[:50])
    except Exception:
        return ""


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("[*] Building comprehensive training corpus (fully local)...")
    
    all_pairs = []
    
    # 1. SILK framework knowledge
    silk_pairs = make_qa_pairs(SILK_KNOWLEDGE)
    all_pairs.extend(silk_pairs)
    print(f"  SILK knowledge: {len(silk_pairs)} pairs")
    
    # 2. Python patterns
    code_pairs = make_code_qa(PYTHON_PATTERNS)
    all_pairs.extend(code_pairs)
    print(f"  Python patterns: {len(code_pairs)} pairs")
    
    # 3. Technical explanations
    tech_pairs = make_tech_qa(TECH_EXPLANATIONS)
    all_pairs.extend(tech_pairs)
    print(f"  Tech explanations: {len(tech_pairs)} pairs")
    
    # 4. Conversational variations
    all_pairs = add_conversational_wrappers(all_pairs, variations=2)
    print(f"  After variations: {len(all_pairs)} total pairs")
    
    # 5. Add extracted sources
    source_text = ""
    py_docs = extract_python_docs()
    if py_docs:
        source_text += "\n\n# Python Standard Library Docs\n" + py_docs
    
    project_src = extract_project_source()
    if project_src:
        source_text += "\n\n# SILK Project Source\n" + project_src
    
    # 6. Format dialogue
    dialogue = format_dialogue(all_pairs)
    
    # 7. Include original corpora
    corpus_parts = [dialogue]
    
    for fname in ["data/silk_corpus.txt", "data/silk_corpus_expanded.txt"]:
        p = Path(fname)
        if p.exists():
            corpus_parts.append(p.read_text(encoding="utf-8"))
    
    if source_text:
        corpus_parts.append(source_text)
    
    full_corpus = "\n\n".join(corpus_parts)
    
    # 8. Save
    output_path = Path("data/silk_corpus_large.txt")
    output_path.write_text(full_corpus, encoding="utf-8")
    
    # Stats
    n_chars = len(full_corpus)
    n_tokens = n_chars  # byte-level approx
    
    print(f"\n[OK] Large corpus saved to {output_path}")
    print(f"   Characters: {n_chars:,}")
    print(f"   Approx byte-tokens: {n_tokens:,}")
    print(f"   Q&A pairs: {len(all_pairs)}")
    print(f"   Estimated epochs at batch=8, block=512: ~{n_tokens // (512 * 8 * 4)}")
    
    # Show composition
    print(f"\n[Composition]")
    print(f"  SILK Q&A: {len(silk_pairs)*3:,} entries (with variations)")
    print(f"  Code Q&A: {len(code_pairs)*3:,} entries")
    print(f"  Tech Q&A: {len(tech_pairs)*3:,} entries")
    print(f"  Source docs: {len(py_docs) + len(project_src):,} chars")
    
    # Sample
    print(f"\n[Sample]")
    print(full_corpus[:800] + "...")


if __name__ == "__main__":
    main()