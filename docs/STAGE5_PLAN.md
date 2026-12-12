# SILK Stage 5 — plan (3B more tokens on the 300M model, 100% free)

Status snapshot: 2026-12-12 17:05 UTC

| Item | Value |
|---|---|
| Base model | 300M, 20L/18H/6KV/1152D, block 1024, BPE vocab 16,384 |
| Base training | step 14,992 / 15,000 · 491M tokens · val **4.7707** (≈1.91 bits/byte) |
| Base weights | `alphatrading2/silk-300m` (root) + archived copy `stage4/silk_model.pt` ✅ |
| Chat SFT (Stage 4b) | running, ~step 100/880, SFT-val 4.1028 (not comparable to pretrain val) |
| Chat data | 30,636 turn examples → 11.52M tokens, EOS after every answer |
| Measured speed | 300M @ 32,768 tok/step: **2.4 s/step ≈ 14,000 tok/s** |
| Free quota | 30 GPU-h/week/account × 2 accounts = **60 GPU-h/week** |

---

## 1. Goal

Take the 300M model from **0.49B → 3.5B tokens** on a better mix, then re-run chat SFT.

Success criteria (honest, measurable):

1. Stage-5 val loss **< 4.45** on a fresh, disjoint validation set (vs 4.7707 now).
2. Chat is correct on simple facts/arithmetic/definitions, stays coherent for 3–5 sentences, and stops cleanly.
3. No fluency regression vs the current chat model.
4. Every session is resumable; nothing is lost if Kaggle kills a run.

---

## 2. Why 3B tokens (and not 1B params)

| Option | Tokens | GPU time | Wall-clock (2 accounts) | Tokens/param |
|---|---|---|---|---|
| **300M (this plan)** | **3B new (3.5B total)** | **~62 h** | **~1.2 weeks** | **11.7** |
| 300M extend | 6B | ~120 h | ~2 weeks | 20 |
| 600M fresh | 3B | ~130 h | ~2.5 weeks | 5 |
| 1B | 2B | ~1,100 h | ~4.5 months | 2 |
| 1B | 3B | ~1,670 h | ~7 months | 3 |

- Today the model has seen only **1.6 tokens per parameter** — badly underfed. 3B puts it at ~11.7, which is where small models actually start to shine.
- The 1B is **28× slower per token** on a T4 (memory-bound at batch 2), so it spends 5 months to learn less than the 300M learns in a week.
- Expected val: 4.77 → **~4.3–4.4**. Bits/byte: 1.91 → **~1.72–1.76**.

---

## 3. Data plan

### 3.1 Mix (target 3.012B BPE tokens ≈ 12.7 GB text)

| Source | Share | Token budget | Text (~) | Reason |
|---|---|---|---|---|
| FineWeb-Edu `sample/10BT` | 84.7% | 2,550M | 10.8 GB | clean, filtered web text (better than plain FineWeb we used before) |
| Code: `codeparrot/codeparrot-clean` | 8.0% | 240M | 1.0 GB | logic / structure / reasoning |
| Math: `open-web-math/open-web-math` | 4.0% | 120M | 0.5 GB | numbers and step-by-step reasoning |
| Stage-3 mix (wiki/books/etc.) | 3.0% | 90M | 0.4 GB | general knowledge, stable style |
| SFT mix (turns) | 0.4% | 12M | 50 MB | primes the chat format during pretraining |
| **Total** | 100% | **3,012M** | **~12.7 GB** | |

Rules:

- **Tokenizer stays the existing 16,384 BPE.** Retraining it would invalidate the base weights — never do that.
- **EOS after every document** (and after every SFT turn) so the model learns boundaries.
- Sources are already deduplicated upstream (FineWeb has its own MinHash dedup); we accept the small residual cross-source duplication risk instead of a 12 GB dedup pass.
- If a source fails to download, its budget is redistributed to FineWeb-Edu — no other change.

### 3.2 Validation split (must be disjoint)

- `val.bin` = **5M tokens**: first ~25,000 FineWeb-Edu docs of shard 000 (excluded from train) + the last 100k tokens of the Stage-3 mix (also excluded from train).
- Fixed seed / fixed order → every session evaluates the same sample.
- Eval uses 40 batches × 2 × 1024 = 82k tokens, so 5M is ample and low-variance.

### 3.3 Shard format

- uint16 little-endian, `parts/part_00.bin … part_12.bin`, **250M tokens each** (500 MB), last part ~12M.
- Total ~6.0 GB on disk / on the Hub — fits Kaggle's 20 GB working disk with room for the 0.64 GB checkpoint and repo clone.
- `meta.json`: vocab size, part list, token counts, chars/token, source budgets.
- Hub dataset: **`alphatrading2/silk-stage5-tokens`** (public, like the stage-4 one).

### 3.4 Build pipeline (CPU kernel — uses zero GPU quota)

`kaggle/tokens5/` (new kernel, `enable_gpu: false`):

1. Stream sources with weighted round-robin by **remaining token budget**, batches of ~2k docs.
2. Tokenize with the frozen `tokenizer.json`, append EOS per doc.
3. `PartWriter` rolls over at exactly 250M tokens, carries the leftover tail into the next part.
4. Upload each finished part immediately (retry ×3); on restart, skip parts already on the Hub with the right size.
5. At the end, write `meta.json` + `tokenizer.json` and print the final token count.

Runtime estimate: ~12.7 GB text at 5–8 MB/s on 4 vCPUs ≈ **35–60 min**, plus downloads/uploads → **1–2 CPU sessions**. If interrupted, it resumes from the last completed part.

---

## 4. Training plan

### 4.1 Warm start

Resume the exact architecture/weights from `alphatrading2/silk-300m` root (step 14,992). The trainer loads `config` from the checkpoint, so there is no chance of a config mismatch.

### 4.2 Schedule

| Setting | Value |
|---|---|
| Absolute target | **107,000 steps** (= +92,008 steps ≈ 3.014B new tokens) |
| Tokens/step | 32,768 (batch 2 × grad-accum 16 × block 1024) |
| LR | cosine **2e-4 → 2e-5**, warmup 1,000 steps (restart warmup) |
| Weight decay / clip | 0.1 / 1.0 |
| Optimizer | AdamW 8-bit (state fits in 16 GB) |
| EMA | off (no benefit at this budget, saves memory) |
| Grad checkpointing | on (required for T4) |
| Eval | every 1,000 steps, 40 batches |
| Save | every 500 steps, keep 1 periodic copy, mirror ckpt+state+config |
| Wall-clock cap | 8.5 h/session |

Expected: 2.4 s/step → **61.3 GPU-hours** total, ~7.4 sessions of 8.3 usable hours.

### 4.3 Checkpoint / resume behaviour

- HF always holds the newest `silk_model.pt` + `train_state.json` (642 MB upload ≈ 30 s).
- A new session downloads data (~6 GB, 4–6 min), restores the checkpoint, and continues — losing at most 500 steps (20 min).
- Adam state restarts after a resume (by design, compact checkpoints); a small transient bump is expected and harmless.

### 4.4 Session + quota policy

- One GPU session at a time (sequential training — two accounts cannot train the same run in parallel).
- Alternate accounts: A, B, A, B… Each 30 h/week → 60 h/week combined.
- CPU tokenizer kernel runs on the other account while a GPU session runs — no quota conflict.
- Queue time does not consume quota; it only delays wall-clock.

### 4.5 Optional (only after core run): context 2048

If quality is good and quota remains: 10k steps at block 2048, batch 1 × accum 32, YaRN factor 2.0 (~0.33B tokens, ~13 h). Deferred — not part of the core plan.

---

## 5. Code changes required

| # | File | Change | Acceptance test |
|---|---|---|---|
| 1 | `silk/train_advanced.py` | `--tokens` accepts comma-separated paths / multiple shards; add `ShardedTokenDataset` (memmap per part, weighted random block access) | unit test: len(dataset) = sum of blocks; sample blocks belong to the right part |
| 2 | `silk/prepare_stage5.py` | Source budgets, weighted round-robin, part writer, resume, upload | dry-run with tiny budgets (1M tokens) writes valid parts + meta |
| 3 | `kaggle/tokens5/script.py` | CPU kernel wrapper around (2) | one real run produces 3.01B tokens |
| 4 | `kaggle/stage5/script.py` | GPU pretraining kernel (resume, archive check, multi-shard flag) | first session decreases val, no OOM |
| 5 | `kaggle/sft300/script.py` | Retarget to stage-5 base; archive current chat as `stage4b/` before overwriting | SFT run completes, archive present |
| 6 | `silk/eval_chat.py` | Fixed 25-prompt suite, 3 samples/prompt, markdown report, val bpb calculator | runs on CPU against any checkpoint |
| 7 | `docs/STAGE5_PLAN.md` | This file | — |

No changes to model architecture, tokenizer, chat format, or the existing stage-4 artifacts.

---

## 6. Runbook

1. **R1 — finish Stage 4b SFT** (running): confirm 880/880, download `silk-300m-chat`, run 10 test prompts locally.
2. **R2 — build data**: push `tokens5`, run until `meta.json` reports ≥ 2.99B tokens; verify part sizes sum and tokenizer round-trip.
3. **R3 — smoke session**: push `stage5`, let one 8.5 h session run; check tok/s ≥ 12k, val at step 16,000 < 4.75, checkpoint mirrored.
4. **R4 — main loop**: 7–8 sessions across both accounts; hourly monitor reports step/val; no intervention unless a gate trips.
5. **R5 — SFT**: 880 steps, lr 2e-5, 2.5 epochs on the same turn corpus; archive old chat first.
6. **R6 — evaluation**: old vs new on the fixed suite; publish an honest table + samples.
7. **R7 — report**: simple-language summary, decision on extending to 5–6B or moving to 600M.

---

## 7. Monitoring

- Hourly automation (`SILK Stage 5 · hourly check`): kernel status + `train_state.json` step/val + weight presence; warns on `error`/`cancelAcknowledged`, stalls, or missing saves.
- Alert conditions: status error; no new save in 90 min while running; val worse for 3 consecutive evals; HF upload failures.
- Daily: check both accounts' remaining GPU quota (Kaggle settings → usage).

---

## 8. Evaluation protocol

- **Quantitative:** val loss + bits/byte on the fresh 5M-token val set; ppl shown but not compared across tokenizers.
- **Fixed suite (25 prompts, 3 samples each, temp 0.7 and 0.3):**
  - identity, greeting, refusal
  - 5 factual (capitals, dates, definitions)
  - 5 arithmetic / counting
  - 5 instruction (list, summarize, rewrite, explain, format)
  - 5 open-ended (story, advice, comparison, code snippet, translation)
- **Scoring:** exact-match for facts/arithmetic; 1–5 manual rubric for coherence, correctness, repetition, stop behaviour.
- Same prompts and seeds for stage-4b and stage-5 models; report both, no cherry-picking.

---

## 9. Budget and timeline

| Phase | GPU-hours | Wall-clock |
|---|---|---|
| Data build (CPU) | 0 | Dec 13 |
| 8 pretraining sessions | ~62 | Dec 14–21 |
| SFT | ~1 | Dec 22 |
| Eval + report | 0 | Dec 22–23 |
| Buffer (queue, retries) | — | to Dec 31 |

Assumes 60 GPU-h/week combined and ~90% session utilization. If one account hits quota earlier, the run finishes ~3–4 days later, not weeks.

---

## 10. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Kaggle kills session | high | 8.5 h cap, save every 500 steps, resume from HF |
| HF upload fails | medium | retry logic; keep local file until confirmed; hourly check flags missing saves |
| Data build interrupted | medium | per-part uploads + resume by part |
| Disk full | low | 6 GB parts + 0.64 GB ckpt + 1 GB repo < 20 GB; prune keeps 1 checkpoint |
| Queue delays | high | CPU work on the other account; no quota cost |
| Val leakage | low | separate reserved docs, fixed at build time |
| Loss plateaus early | medium | decision gate G3 (below) |
| Mix too web-heavy | medium | 12% code+math, 3% books/wiki; compare val per source if needed |
| Tokenizer mismatch | very low | tokenizer frozen and stored next to shards/checkpoint |

---

## 11. Decision gates

- **G1 (data):** ≥ 2.99B tokens, disjoint val, round-trip decode OK. If not → fix build, do not start GPU.
- **G2 (first session):** tok/s ≥ 12k, val < 4.75 at step 16,000. If not → stop, inspect log/memory.
- **G3 (1.5B new tokens, ~step 61k):** val ≤ 4.50 → continue to 3B. If val > 4.55 → check LR/data before spending the rest.
- **G4 (3B done):** val < 4.45 → SFT. If plateaued ≥ 4.55 → consider 600M next instead of more tokens.
- **G5 (after SFT):** beats stage-4b chat on the fixed suite → ship. If not → investigate SFT data/format before training more.

---

## 12. Non-goals (deliberately excluded)

- No tokenizer retraining, no vocab resize, no architecture change mid-run.
- No 1B/7B attempts on free tier.
- No deletion of stage-4 artifacts (`stage4/`, chat repo history).
- No paid cloud, no external APIs.

---

## 13. Stage 6 preview (only if G4 says the 300M is saturated)

600M (e.g., 24L/16H/1280D, block 1024) on the same 3B-token corpus: ~6.5k tok/s → ~128 GPU-h → **~2.5 weeks**. Reuses the exact data, tokenizer, kernels and SFT corpus, so switching costs only new preset + config.
