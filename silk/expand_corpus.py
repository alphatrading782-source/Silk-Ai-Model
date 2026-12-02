#!/usr/bin/env python3
"""
Fully local corpus expansion for SilkLM training.
Generates high-quality synthetic training data from seed knowledge
using templates, variations, and programmatic construction — no APIs, no Ollama.
"""

from __future__ import annotations

import random
import itertools
from pathlib import Path
from typing import List, Tuple


# ──────────────────────────────────────────────────────────────
# SEED KNOWLEDGE: Core facts about SILK that every sample should reinforce
# ──────────────────────────────────────────────────────────────

SILK_FACTS = [
    ("SILK", "a modular AI model and agent framework"),
    ("SILK", "designed to run 100% locally with persistent memory"),
    ("SILK", "supports step-by-step planning via Plan-Execute-Verify loops"),
    ("SILK", "uses MCP (Model Context Protocol) for external tool integration"),
    ("SILK", "has SQLite-backed long-term memory and task checkpoints"),
    ("SILK", "can generate video via Gemini Omni when cloud provider is configured"),
    ("SilkLM", "a decoder-only Transformer with RoPE, RMSNorm, SwiGLU, and GQA"),
    ("SilkLM", "uses a byte-level UTF-8 tokenizer (vocab_size=260)"),
    ("SilkLM", "supports presets: nano (~1.8M), small (~13M), medium (~42M), large (~320M+)"),
    ("SilkLM", "uses weight tying between token embeddings and output head"),
    ("RoPE", "encodes positions by rotating query/key vectors in pairs of dimensions"),
    ("RMSNorm", "normalizes using root mean square without subtracting the mean"),
    ("SwiGLU", "a gated feed-forward activation: SiLU(gate) * up, projected down"),
    ("GQA", "Grouped-Query Attention shares key/value heads across query heads"),
    ("Plan-Execute-Verify", "breaks goals into numbered steps, executes each, verifies result"),
    ("MCP", "Model Context Protocol: JSON-RPC 2.0 over stdio for tool servers"),
    ("ByteTokenizer", "lossless UTF-8 byte tokenizer with BOS=257, EOS=258, PAD=256"),
    ("SilkLocalProvider", "runs trained SilkLM checkpoints locally with zero external APIs"),
    ("OllamaProvider", "runs open-weights models locally via Ollama HTTP API"),
    ("GeminiProvider", "routes to Google Gemini models via google-genai SDK"),
    ("RouterProvider", "routes between fast and reasoning models per turn"),
]


TECHNICAL_QA_TEMPLATES = [
    # Definition questions
    ("What is {concept}?", "{concept} is {definition}."),
    ("Explain {concept}.", "{concept}: {definition}"),
    ("Define {concept}.", "{concept} refers to {definition}."),
    ("How would you describe {concept}?", "{concept} is {definition}."),
    
    # How/Why questions
    ("How does {concept} work?", "{concept} works by {definition}."),
    ("Why use {concept}?", "{concept} is used because {definition}."),
    ("What does {concept} do?", "{concept} {definition}."),
    
    # Comparison/relation
    ("What is the difference between {c1} and {c2}?", 
     "{c1} is {d1}, while {c2} is {d2}."),
    ("How does {c1} relate to {c2}?", 
     "{c1} {d1}; {c2} {d2}. They work together in SILK."),
    
    # Code/implementation
    ("Show me a Python example of {concept}.", 
     "Here is a Python example:\n```python\n{code}\n```"),
    ("How do I implement {concept} in Python?", 
     "Implementation sketch:\n```python\n{code}\n```"),
]


CODE_EXAMPLES = {
    "list comprehensions": 
        "squares = [x * x for x in range(10) if x % 2 == 0]\n# [0, 4, 16, 36, 64]",
    "prime check": 
        "def is_prime(n: int) -> bool:\n    if n < 2: return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0: return False\n    return True",
    "binary search": 
        "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target: return mid\n        if nums[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1",
    "RMSNorm": 
        "class RMSNorm(nn.Module):\n    def __init__(self, dim, eps=1e-6):\n        super().__init__()\n        self.weight = nn.Parameter(torch.ones(dim))\n        self.eps = eps\n    def forward(self, x):\n        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight",
    "SwiGLU": 
        "class SwiGLU(nn.Module):\n    def __init__(self, dim, dropout):\n        super().__init__()\n        hidden = int(8 * dim / 3)\n        self.w_gate = nn.Linear(dim, hidden, bias=False)\n        self.w_up = nn.Linear(dim, hidden, bias=False)\n        self.w_down = nn.Linear(hidden, dim, bias=False)\n        self.drop = nn.Dropout(dropout)\n    def forward(self, x):\n        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))",
    "RoPE": 
        "def apply_rope(x, cos, sin):\n    half = x.shape[-1] // 2\n    x1, x2 = x[..., :half], x[..., half:]\n    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)",
    "GQA": 
        "class CausalSelfAttention(nn.Module):\n    def __init__(self, cfg):\n        self.n_head = cfg.n_head\n        self.n_kv_head = cfg.n_kv_head\n        self.kv_repeat = cfg.n_head // cfg.n_kv_head\n        # ... q/k/v projections with grouped queries",
    "SilkLM forward": 
        "def forward(self, idx, targets=None):\n    cos, sin = build_rope_cache(idx.size(1), self.cfg.n_embd // self.cfg.n_head, idx.device)\n    x = self.drop(self.tok_emb(idx))\n    for block in self.blocks:\n        x = block(x, cos, sin)\n    logits = self.lm_head(self.norm_f(x))\n    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets else None\n    return logits, loss",
    "ByteTokenizer encode": 
        "def encode(self, text, add_bos=True, add_eos=False):\n    tokens = list(text.encode('utf-8'))\n    if add_bos: tokens = [self.BOS_ID, *tokens]\n    if add_eos: tokens.append(self.EOS_ID)\n    return tokens",
    "training loop": 
        "for step in range(1, steps + 1):\n    lr = cosine_lr(step, steps, max_lr, min_lr)\n    for g in optimizer.param_groups: g['lr'] = lr\n    xb, yb = get_batch(train_data)\n    with autocast():\n        _, loss = model(xb, yb)\n    loss.backward()\n    clip_grad_norm_(model.parameters(), 1.0)\n    optimizer.step()",
}


# ──────────────────────────────────────────────────────────────
# GENERATION FUNCTIONS
# ──────────────────────────────────────────────────────────────

def generate_fact_qa() -> List[Tuple[str, str]]:
    """Generate Q&A pairs from SILK_FACTS using templates."""
    pairs = []
    facts_dict = {c: d for c, d in SILK_FACTS}
    
    for concept, definition in SILK_FACTS:
        # Basic definition templates
        for q_template, a_template in TEMPLATES[:4]:  # definition-style
            q = q_template.format(concept=concept)
            a = a_template.format(concept=concept, definition=definition)
            pairs.append((q, a))
        
        # How/why templates
        for q_template, a_template in TEMPLATES[4:7]:
            q = q_template.format(concept=concept)
            a = a_template.format(concept=concept, definition=definition)
            pairs.append((q, a))
    
    # Cross-concept comparisons
    concepts = list(facts_dict.keys())
    for i, c1 in enumerate(concepts):
        for c2 in concepts[i+1:i+3]:  # limit combinations
            q = "What is the difference between {} and {}?".format(c1, c2)
            a = "{} is {}; while {} is {}.".format(c1, facts_dict[c1], c2, facts_dict[c2])
            pairs.append((q, a))
    
    return pairs


TEMPLATES = [
    ("What is {concept}?", "{concept} is {definition}."),
    ("Explain {concept}.", "{concept}: {definition}"),
    ("Define {concept}.", "{concept} refers to {definition}."),
    ("How would you describe {concept}?", "{concept} is {definition}."),
    ("How does {concept} work?", "{concept} works by {definition}."),
    ("Why use {concept}?", "{concept} is used because {definition}."),
    ("What does {concept} do?", "{concept} {definition}."),
]


def generate_code_qa() -> List[Tuple[str, str]]:
    """Generate code-focused Q&A pairs."""
    pairs = []
    for concept, code in CODE_EXAMPLES.items():
        pairs.append((
            f"Show me a Python example of {concept}.",
            f"Here is a Python example:\n```python\n{code}\n```"
        ))
        pairs.append((
            f"How do I implement {concept} in Python?",
            f"Implementation sketch:\n```python\n{code}\n```"
        ))
        pairs.append((
            f"Write {concept} in Python.",
            f"```python\n{code}\n```"
        ))
    return pairs


def generate_silk_usage_qa() -> List[Tuple[str, str]]:
    """Generate SILK CLI/usage Q&A pairs."""
    usage_pairs = [
        # CLI commands
        ("How do I check SILK configuration?", 
         "Run `python -m silk doctor` to check provider, data dir, MCP config, and Ollama reachability."),
        ("How do I start a chat with SILK?", 
         "Run `python -m silk chat` for an interactive session with memory and tools."),
        ("How do I create a long-term task?", 
         "Run `python -m silk task add \"Title\" --goal \"Detailed goal\"` to create a persistent task."),
        ("How do I list tasks?", 
         "Run `python -m silk task list` to see all tasks with status and step counts."),
        ("How do I run a task?", 
         "Run `python -m silk task run <task_id>` to execute or resume a task with Plan-Execute-Verify."),
        ("How do I generate a video?", 
         "Run `python -m silk video \"prompt\" --duration 5 --output media/out.mp4` (requires Gemini API key)."),
        ("How do I train SilkLM?", 
         "Run `python -m silk train data/corpus.txt --preset small --steps 1000` to train from scratch."),
        ("How do I resume training?", 
         "Add `--resume` flag to continue from the last checkpoint in silk_data/."),
        ("What presets are available?", 
         "Presets: nano (~1.8M params), small (~13M), medium (~42M), large (~320M+). Use --preset flag."),
        ("How do I use a local model only?", 
         "Set `SILK_PROVIDER=ollama` and run Ollama, or `SILK_PROVIDER=silk-local` with a trained checkpoint."),
        
        # Architecture
        ("What architecture does SilkLM use?", 
         "SilkLM is a decoder-only Transformer with RoPE positional embeddings, RMSNorm, SwiGLU feed-forward, and Grouped-Query Attention."),
        ("What tokenizer does SilkLM use?", 
         "ByteTokenizer: lossless UTF-8 byte-level tokenizer with vocab_size=260 (256 bytes + BOS/EOS/PAD/UNK)."),
        ("How does SILK handle long-term memory?", 
         "SQLite-backed MemoryStore with keyword search. Agents save/recall memories via save_memory/recall_memory tools."),
        ("How does SILK run persistent tasks?", 
         "Tasks stored in SQLite with checkpoints. Agent runs Plan-Execute-Verify: plans steps, executes each with checkpoints, verifies final result."),
        ("What is MCP in SILK?", 
         "Model Context Protocol: SILK connects to stdio MCP servers, discovers tools via tools/list, calls them via tools/call."),
        ("How do I add an MCP server?", 
         "Add server config to mcp_servers.json with command and args. SILK starts them on agent initialization."),
        ("What providers does SILK support?", 
         "Three providers: ollama (local open-weights), gemini (cloud), silk-local (your trained SilkLM). RouterProvider routes between fast/reasoning."),
        ("How does RouterProvider work?", 
         "Routes 'fast' mode to a quick model (e.g., gemini-4-hydrogen) and 'reasoning' mode to a deep model (e.g., gemini-4-carbon)."),
        
        # Training details
        ("What optimizer does SilkLM training use?", 
         "AdamW with weight_decay=0.05, cosine LR schedule with warmup, gradient accumulation, and AMP on CUDA."),
        ("How is validation loss used?", 
         "Best checkpoint saved by lowest validation loss. Evaluation runs every steps//10 iterations."),
        ("What is weight tying in SilkLM?", 
         "Token embedding matrix is shared with the output lm_head: self.tok_emb.weight = self.lm_head.weight."),
        ("How does gradient accumulation work?", 
         "Accumulates gradients over grad_accum_steps micro-batches before optimizer step, simulating larger batch size."),
    ]
    return usage_pairs


def generate_conversational_variations(pairs: List[Tuple[str, str]], n_variations: int = 3) -> List[Tuple[str, str]]:
    """Create conversational variations of Q&A pairs."""
    variations = []
    prefixes = ["", "User: ", "Human: ", "Q: "]
    suffixes = ["", "\nAssistant:", "\nAI:", "\nA:"]
    
    for q, a in pairs:
        variations.append((q, a))  # original
        for _ in range(n_variations):
            q_var = random.choice(prefixes) + q
            a_var = a + random.choice(suffixes)
            variations.append((q_var, a_var))
    return variations


def format_as_dialogue(pairs: List[Tuple[str, str]]) -> str:
    """Format Q&A pairs as dialogue transcript for training."""
    lines = []
    for q, a in pairs:
        lines.append(f"User: {q}")
        lines.append(f"Assistant: {a}")
        lines.append("")  # blank line between exchanges
    return "\n".join(lines)


def main():
    print("[*] Expanding SILK training corpus (fully local, no APIs)...")
    
    all_pairs = []
    
    # 1. Fact-based Q&A
    fact_pairs = generate_fact_qa()
    all_pairs.extend(fact_pairs)
    print(f"  Generated {len(fact_pairs)} fact-based Q&A pairs")
    
    # 2. Code examples
    code_pairs = generate_code_qa()
    all_pairs.extend(code_pairs)
    print(f"  Generated {len(code_pairs)} code Q&A pairs")
    
    # 3. SILK usage/CLI
    usage_pairs = generate_silk_usage_qa()
    all_pairs.extend(usage_pairs)
    print(f"  Generated {len(usage_pairs)} usage Q&A pairs")
    
    # 4. Conversational variations
    all_pairs = generate_conversational_variations(all_pairs, n_variations=2)
    print(f"  After variations: {len(all_pairs)} total pairs")
    
    # 5. Format and save
    corpus_text = format_as_dialogue(all_pairs)
    
    # Also include original seed corpus
    seed_path = Path("data/silk_corpus.txt")
    if seed_path.exists():
        seed_text = seed_path.read_text(encoding="utf-8")
        corpus_text = seed_text + "\n\n" + corpus_text
    
    output_path = Path("data/silk_corpus_expanded.txt")
    output_path.write_text(corpus_text, encoding="utf-8")
    
    # Stats
    n_chars = len(corpus_text)
    n_lines = corpus_text.count("\n")
    approx_tokens = n_chars  # byte-level ~1 char ≈ 1 token
    
    print(f"\n[OK] Expanded corpus saved to {output_path}")
    print(f"   Characters: {n_chars:,}")
    print(f"   Lines: {n_lines:,}")
    print(f"   Approx byte-tokens: {approx_tokens:,}")
    print(f"   Q&A pairs: {len(all_pairs)}")
    
    # Show sample
    print("\n[Sample] Sample from expanded corpus:")
    print(corpus_text[:500] + "...")


if __name__ == "__main__":
    main()