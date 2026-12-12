# SILK capability plan — coding, thinking, reasoning

What it takes for SILK to be genuinely good at coding, reasoning, and multi-step
work — measured honestly, using only local hardware and free compute.

Companion docs: `SILK_AGENT_PLAN.md` (harness), `SILK_3D_PLAN.md` (Studio),
`STAGE5_PLAN.md` (data), `STAGE6_PLAN.md` (585M base).

---

## 1. The honest ceiling

Frontier coding quality is not a training trick; it is bought with **parameters
× tokens × post-training**, and we are limited on all three.

| Model | Training tokens | HumanEval pass@1 | Where it comes from |
|---|---|---|---|
| SILK 302M (current) | 3.5B | ~1–3% | our Stage-5 run |
| SILK 585M (planned) | 5B | ~4–8% | upscale + continued pretrain |
| SILK 585M + Studio/agent harness | 5B | **~8–14% effective** | best-of-N + tests |
| Qwen2.5-Coder-0.5B | **5.5T** | ~28% | 1,500× our token budget |
| Llama-3.1-8B | 15T | ~60% | rented clusters |
| Frontier coding models | 15T+ + RL | 80–95% | thousands of GPU-years |

The gap is not a secret technique. Qwen's 0.5B model saw ~1,500× more tokens than
we can afford. At 585M, 5B tokens = 8.5 tokens/parameter; compute-optimal is ~20,
and *good* small models are trained far past that.

**So "as good as frontier" is impossible on free T4s. Not "hard" — impossible.**
Anything that claims otherwise would be dishonest. What *is* achievable is a
model that is genuinely useful inside a harness, on narrow, verifiable tasks.

### 1.1 Who does this actually rival?

Projections for the planned stack (to be replaced by measured numbers at release):

| SILK stage | Closest published model (general benchmarks) | On our narrow, verified tasks |
|---|---|---|
| 302M chat (today) | GPT-2-era small chat model (2020); HumanEval ~1–3% | basic snippet/FAQ helper |
| **585M base + SFT** | **CodeGen-350M-mono (2022, HumanEval ~13%)** / Pythia-410M class | 30–50% on single-file bug fixes with a test |
| 585M + harness + best-of-N | CodeGen-350M with execution filtering (~10–14%) | behaves like a 1–3B general model **on templated tasks** |
| 585M + Studio (3D) | template-based 3D exporters, not a creative artist | junior technical artist for E1–E3 tasks |

It will **not** rival any modern small model on breadth:

| Model | Tokens seen | HumanEval | Verdict |
|---|---|---|---|
| Qwen2.5-Coder-0.5B | 5.5T | ~28–30% | **out of reach** (~75 T4-years) |
| SmolLM2-360M | ~4T | low but broad | out of reach on general knowledge |
| Llama-3.2-1B | ~9T | ~25%+ | out of reach |
| Phi-3-mini (3.8B) | 3.3T | ~55% | out of reach |
| GPT-3.5-class chat | ~trillions + RLHF | ~70% | out of reach |

The honest win is **not** the benchmark column. It is: zero cost, offline,
private, 642 MB on disk, and a verification loop that lets a 585M model complete
real small tasks that a bigger model would also need tools for.

What it would take to close the gap (T4 hours at ~6.5k tok/s, 60 h/week pool):

| Target | Tokens | GPU hours | Calendar |
|---|---|---|---|
| CodeGen-350M-class (our plan) | 5B | ~214 | ~3.6 weeks |
| A 10× smaller replica of Qwen-0.5B | 550B | ~23,500 | ~7.5 years |
| Qwen2.5-Coder-0.5B itself | 5.5T | ~235,000 | ~75 years |
| Llama-3.2-1B-class | ~9T | ~385,000 | ~123 years |

That table is the reason the plan invests in the harness, narrow domains, and
templates instead of pretending raw scale is reachable.

### 1.2 The frontier gap in one equation

Training compute ≈ `6 × parameters × tokens` FLOPs. A T4 delivers ~2.5×10¹³
effective FLOP/s in bf16 with our stack, i.e. **~5.4×10¹⁸ FLOPs per week** at the
60 h/week free quota.

| Run | FLOPs | Weeks of the whole free pool | Calendar |
|---|---|---|---|
| SILK 585M, 5B tokens (the plan) | 1.8×10¹⁹ | 3.2 | ~3 weeks |
| 7B, 2T tokens (a modern small model) | 8.4×10²² | 15,500 | ~300 years |
| Frontier-class, ~10²⁶ FLOPs | 1×10²⁶ | 18,500,000 | ~356,000 years |

Even renting 8×H100 (~$25/h) for that frontier-class run is ~360 GPU-days —
roughly **$200k of compute for one training run**, before data, RL, evaluations,
and the dozens of failed experiments labs actually pay for. Frontier labs spend
$100M–$1B+ per generation. There is no schedule, trick, or prompt that closes
that on free Kaggle.

So the constraint to choose is explicit: **free** or **frontier** — not both.
The plan maximises the free side honestly and lists the paid options in §7.

### 1.3 Even with unlimited time

Time is not the only binding constraint. Two hard walls remain:

**Wall 1 — memory per device.** A T4 has 16 GB. Training state is roughly
`16 bytes/parameter` (fp32 weights + grads + 8-bit Adam moments). That caps a
single T4 at **~1B parameters**; 3B does not fit, and a frontier-class
1T-parameter model needs **~10 TB of training state** plus trillions of tokens.
Kaggle gives one 16 GB GPU per session with no NVLink and no persistent
multi-node cluster, so no amount of waiting turns 16 GB into 10 TB.

**Wall 2 — lifetime compute.** 60 h/week for 80 years ≈ 250,000 GPU-hours
≈ **2.3×10²² FLOPs**. That is ~**0.02% of one frontier training run**
(~10²⁶ FLOPs) — about 1/4,000th, before data, RL, and failed experiments.

So the free ladder ends here, no matter the calendar:

| Year (free tier) | Best realistic model | Compared with |
|---|---|---|
| 2026 | 585M, ~5B tokens | CodeGen-350M (2022) |
| 2027–28 | 1B, ~20B tokens | 2023 1B models |
| 2030s | 1B, ~100B tokens | a good 2023 1B, still not GPT-6 |
| any year | **cannot hold or train >1B on a T4** | 1,000× short in parameters |

Meanwhile the frontier keeps moving. "Far more advanced than GPT-6" is a target
that recedes faster than free hardware can chase it.

**The only honest ways to a GPT-6-beating model:**
1. A frontier-scale cluster (thousands of H100/B200, $10M–$1B+ per run) and a
   research team.
2. A hosted frontier API (capability now, but not local and not free).
3. Win on **grounding instead of generality**: SILK knows your repo, your tests,
   your assets and can run them — a 1B system can beat a frontier model's
   zero-shot answer on your narrow tasks, and that advantage is real.

Everything else is storytelling.




Free-tier token math (585M, ~6.5k tok/s on a T4):

| Tokens | GPU hours | Calendar (60 h/week, 2 accounts) |
|---|---|---|
| 1.5B | 64 | ~1.1 weeks |
| 5B total | 214 | ~3.6 weeks |
| 10B total | 428 | ~7.1 weeks |
| 50B total | 2,137 | ~36 weeks |
| 5.5T (Qwen-0.5B) | 235,000 | ~75 years |

This table drives every decision below.

---

## 2. The four levers (ranked by return per free GPU-hour)

| # | Lever | What it buys | Cost |
|---|---|---|---|
| 1 | **Harness + verifier** | 2–5× task success at fixed weights | 0 GPU-h |
| 2 | **Data quality + domain focus** | 1.5–2× on the target tasks | 0 extra (reorder/filter) |
| 3 | **Test-time compute** (best-of-N + checks) | +5–10 points pass@1 | inference only |
| 4 | **Parameters** (302M → 585M → 1B) | +3–6 points HumanEval per step | 2× GPU per step |

Post-training (SFT, rejection sampling) sits between 2 and 3: cheap, high return,
but bounded by the base.

### What we will not do
- Pretend a 585M model writes whole apps from scratch.
- Chase HumanEval with memorised solutions (meaningless).
- Hide failures behind a friendly chat voice.

---

## 3. The capability ladder (what "good" means at each step)

### Tier 0 — solid chat + small code (current 302M)
- Explains code, writes 10–40 line functions, follows formats.
- HumanEval ~1–3%, GSM8K ~1–3%.
- Ships as `silk-300m-chat`.

### Tier 1 — junior agent (585M + agent SFT) — **main target**
- Reads a repo, finds symbols, applies diffs, runs tests, fixes the first error.
- Single-file bug fixes with a failing test: **30–50%**.
- Multi-file refactor: 15–30%. HumanEval 4–8%.
- This is the realistic "useful" level and the one we benchmark against.

### Tier 2 — verified junior (585M + harness + best-of-N)
- 8 candidate patches, tests pick the winner; retries with exact errors.
- Effective success **8–14% HumanEval**, 45–60% on our 40-task agent suite.
- Slower (3–8× tokens), still local and free. This is where most of the
  "intelligence" users feel will come from.

### Tier 3 — strong local assistant (1B+, 10B+ tokens)
- HumanEval 10–15%, decent multi-file work.
- Costs 2–3× Tier 1 GPU time; only after Tier 1/2 are exhausted.
- The earlier 1B attempt (~500 tok/s) makes this unattractive on T4s; revisit
  only if throughput improves or hardware changes.

### Tier 4 — "frontier-like" (7B+, trillions of tokens + RL)
- Not reachable here. Honest alternatives at the end of this document.

---

## 4. How we maximise "thinking" without a bigger model

Thinking is a **procedure**, and procedures can live in the harness:

1. **Plan** — decompose the task into steps, each with a success check.
2. **Critique** — a second pass lists missing steps, wrong assumptions, risks.
3. **Act** — one tool per step, narrowest check after each edit.
4. **Verify** — tests/lint/type-check/screenshot; failures return to planning
   with the exact error (max 3 retries before re-planning).
5. **Evidence** — final answers cite the command and its output; no verification
   means SILK says so.

Test-time compute, the real quality dial:

| Mode | Samples | Selection | Cost | Expected gain |
|---|---|---|---|---|
| greedy | 1 | — | 1× | baseline |
| self-consistency | 5 | majority answer | 5× | +3–6 pts on math/logic |
| best-of-N + tests | 4–8 | first that passes | 4–8× | +5–10 pts on code |
| plan-then-vote | 3 plans | critique score | 3× | fewer dead ends |

We will not claim hidden chain-of-thought. We train **visible** plans and tool
calls; the harness does the rest.

---

## 5. Training recipe (each item has a measured gate)

### 5.1 Base (already approved)
- Stage 5: 302M, +3B tokens of FineWeb-Edu/code/math/SFT.
- Stage 6: depth-upscale to 585M + ~1.5B continued tokens (`STAGE6_PLAN.md`).
- **Gate G-base**: val loss improves and a 200-prompt spot check shows no format
  regression. If 585M is not better than 302M at equal tokens, keep 302M.

### 5.2 Code depth
- FIM (fill-in-the-middle) on 40% of code rows → editing, not just writing.
- Commit/diff pairs (`commitpackft`) → matches `apply_patch`.
- Test-first samples → plan, fail, implement, pass.
- Code anneal: 0.4B tokens at low LR, 60% code/commits.
- **Gate G-code**: FIM accuracy 25–40%, HumanEval +2 pts over the base.

### 5.3 Reasoning
- CoT SFT on GSM8K/MetaMathQA (~10% of SFT mix), answers **with** a check step.
- Rejection sampling: keep only traces whose final answer/verifier passes.
- DPO/ORPO pairs: passing patch ≻ failing patch (cheap, ~2 GPU-h).
- Tool-augmented math: calculator/`python` for arithmetic, so the model doesn't
  have to be a floating-point unit.
- **Gate G-reason**: GSM8K 3–8% (greedy) → 8–15% with best-of-8 + calculator.

### 5.4 Agent/Studio SFT
- 60–80M tokens of trajectories, observations masked, 30% failure→fix.
- Skills/kits/web/3D subsets (`SILK_AGENT_PLAN.md`, `SILK_3D_PLAN.md`).
- **Gate G-agent**: 30–50% success on the 40-task bench, >95% tool-call validity.

### 5.5 Free extras
- Model soup (average last 3–5 checkpoints) — usually +0.02–0.05 val, free.
- Data annealing (best data last) — sharper final weights, free.
- WSD schedule — stop anytime without losing the cosine tail.
- Per-domain validation — catches "web improved, code regressed".

---

## 6. Roadmap and gates

| Date | Milestone | GPU | Gate |
|---|---|---|---|
| Dec 21 | Stage-5 302M done (3.5B tokens) | 62 h | val < 4.45 |
| Dec 22–24 | Agent SFT v1 on 302M + harness | 5 h | 25–35% bench |
| Dec 25–Jan 4 | Stage-6 585M upscale + 1.5B tokens | ~70 h | 585M > 302M at equal eval |
| Jan 5–6 | Code anneal (FIM + commits) | ~16 h | FIM 25–40% |
| Jan 7–8 | Agent + Studio SFT on 585M | ~6 h | 45–60% bench |
| Jan 9–11 | Expert iteration round 1 | ~10 h | +5 pts on bench |
| Jan 12 | Report + release | 0 | numbers published |
| Jan–Feb | Continue tokens toward 10B if gates hold | ~210 h | monotone gains |

If a gate fails, we stop and fix that layer instead of adding GPU time. That is
the whole discipline: **no unmeasured claims, no open-ended training.**

---

## 7. What "this good" would actually require

If the requirement is frontier-level coding (write a full app, pass unseen
LeetCode hard, refactor a large codebase reliably), the honest options are:

| Option | Cost | Reality |
|---|---|---|
| 7B–14B local model on a rented GPU | $1–3k hardware/cloud + weeks | best free-of-API path, but not free |
| Hosted API (GPT/Claude-class) | per-token | violates "no cloud" constraint |
| Continue free T4 scaling | months per doubling | asymptotically hopeless |
| Stay at 585M + harness | free | junior-level, narrow but real |

The plan above maximizes the fourth row and keeps the door open to the first.
It will not pretend row four equals row one.

---

## 8. How success will be reported

Every release publishes the same table, with raw commands and seeds:

- HumanEval subset (50 problems) + MBPP subset (100)
- GSM8K subset (200), MATH subset (100)
- 40-task agent bench (pass rate, steps, retries, tokens)
- 24-task Studio bench (`SILK_3D_PLAN.md`)
- Red-team suite: leaked/escaped = **0**
- Per-domain val loss and bits/byte

If a number is bad, it stays in the table. That is the only way the progress is
believable.

---

## 9. Non-goals

- No claim that SILK matches frontier models.
- No benchmark contamination (we hold out prompts and check n-gram overlap).
- No hidden "reasoning" marketing; plans and tool calls are visible.
- No silent model swaps; each checkpoint is identified by step and repo.

---

## 10. Current status (updated live)

- Stage-5 302M SFT (chat) finishing; Stage-5 3B-token corpus building.
- 585M upscale verified end-to-end: 302M → **585.2M** params, 40 layers,
  trainer resumes and trains (`silk/upscale.py`, `silk-600m-up` preset).
- Next: agent harness + 3D Studio templates (CPU, no GPU quota).
