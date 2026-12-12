# Stage 6 — 585M base by depth up-scaling

Turn the trained 302M model into a ~585M model without paying for a from-scratch
600M run, then continue pretraining on the Stage-5 corpus.

Prerequisite: `docs/STAGE5_PLAN.md` complete (302M, ~3.5B tokens) and the agent
SFT v1 result. Everything here runs on the same free T4 setup.

---

## 1. Why up-scale instead of training 600M from scratch

Training a 600M model from scratch needs ~2× the FLOPs per token *and* ~2× the
tokens for the same tokens/parameter. On free T4 hours that is 4× the calendar
time for a model that has to relearn everything.

Depth up-scaling (Net2Net / DUS style) starts from the 302M weights:

| Path | New tokens | GPU hours | Calendar | Starts from |
|---|---|---|---|---|
| 600M from scratch (5B tokens) | 5B | ~214 h | ~3.6 weeks | random |
| **585M upscale (1.5B tokens)** | 1.5B | **~64 h** | **~1.1 weeks** | 302M trained |
| 585M from scratch (3.5B, Stage-5 corpus) | 3.5B | ~150 h | ~2.5 weeks | random |

The upscaled model keeps the Stage-4/5 knowledge (web, code, math, chat) and
only has to adapt to the new depth. It is not identical to a from-scratch 585M,
but it is by far the best quality per free GPU-hour.

**Verified locally:** `silk/upscale.py` turns the 302.0M checkpoint into
**585.2M** params (20 → 40 layers), the key set matches `silk-600m-up` exactly,
and `train_advanced.py --resume` loads it and trains (2-step CPU smoke test).

---

## 2. Architecture

| Field | Value |
|---|---|
| Preset | `silk-600m-up` |
| Parameters | 585,157,761 (with the 16k BPE) |
| Layers | 40 (each Stage-4 block duplicated) |
| Width | 1152 (unchanged) |
| Heads | 18 / 6 KV (unchanged) |
| Context | 1024 |
| Vocab | 16,384 (frozen BPE) |
| Init | `silk/upscale.py`: copy blocks, duplicate attention `proj` and MLP `w_down` scaled ×0.5 |
| Grad checkpointing | on |
| Optimizer | AdamW 8-bit, no EMA |

Depth duplication rule: source block `i` → target blocks `2i` and `2i+1`.
Everything outside `blocks.*` is copied unchanged. `train_state.step` resets to 0
so the new cosine schedule starts clean.

---

## 3. Data

Reuse the Stage-5 parts (`alphatrading2/silk-stage5-tokens`), 3B tokens:

| Source | Share |
|---|---|
| FineWeb-Edu | 84.7% |
| code (codeparrot-clean) | 8% |
| math (open-web-math) | 4% |
| Stage-3 mix | 3% |
| SFT turns | 0.4% |

Stage 6 trains **1.5B tokens** (half of the corpus, a partial second epoch).
Repetition at this level is harmless and avoids another CPU data build.

Validation: the same reserved FineWeb-Edu holdout (`val.bin`, ~8.2M tokens) so
302M and 585M are directly comparable on the same data.

### 3.1 Code anneal (Stage 6b, after 6a)

0.4B tokens at low LR with a code-heavy mix — built later by `silk/data/fim.py`:

| Share | Data |
|---|---|
| 45% | code files + FIM variants |
| 15% | commit/diff pairs |
| 20% | math CoT |
| 20% | FineWeb-Edu |

LR 5e-5 → 5e-6, ~12,200 steps at 32,768 tok/step, ~17 GPU-h.

---

## 4. Training settings

| Setting | Value |
|---|---|
| Steps | 45,776 (1.5B / 32,768) |
| Batch × accum | 2 × 16 |
| Tokens/step | 32,768 |
| LR | 1e-4 → 1e-5 cosine, warmup 500 |
| Weight decay | 0.1 |
| Grad clip | 1.0 |
| Precision | bf16 autocast + fp32 master weights |
| Eval | every 1,000 steps, 40 batches |
| Save | every 500 steps (fp16 weights + state) + HF mirror |
| Max session | 8.5 h |
| Throughput estimate | ~6.5k tok/s (~5 s/step) → **~64 GPU-h** |
| Memory estimate | ~9–11 GB on a 16 GB T4 |
| Fallback | batch 1 × accum 32, or block 512 |

Sessions: ~8 × 8.5 h. With two accounts alternating, ~4–5 days wall-clock.

---

## 5. Runbook

1. **Upscale** (CPU, 1 min):
   ```bash
   python -m silk.upscale \
     --src silk_data_stage5/silk_model.pt \
     --dst silk_data_stage6/silk_model.pt \
     --eval-tokens data/stage5/val.bin
   ```
   Confirm `[dst] 40 layers (2x), 585.2M params` and the architecture check.
2. **Upload** the upscaled checkpoint to `alphatrading2/silk-585m` under
   `stage6-init/silk_model.pt`; archive nothing else (the 302M stays in
   `alphatrading2/silk-300m`).
3. **Run** `kaggle/stage6/` (same pattern as `kaggle/stage5/`): fetch parts,
   fetch init weights, `--resume`, 45,776 steps, 8.5 h cap, mirror every save to
   `alphatrading2/silk-585m`.
4. **Gate G6a**: at 1.5B tokens the val loss must beat the final 302M val on the
   same `val.bin`. Expect a clear drop (bigger model, same data). If it is worse,
   stop and inspect (LR too high, duplication damage, bad shards).
5. **Soup** the last 3 checkpoints (fp16 average) and evaluate both; keep the
   better one as `stage6/silk_model.pt`.
6. **Code anneal** (Stage 6b) on the same harness, 0.4B tokens.
7. Hand the base to agent/Studio SFT; archive the pre-SFT base under `base/`.

---

## 6. Gates

| Gate | Check | Pass |
|---|---|---|
| G6-init | upscale shape + loss continuity | keys exact, loss within ~+0.1 of source |
| G6-mem | first 50 steps on T4 | no OOM, >5k tok/s |
| G6-mid | val at 500M new tokens | below 302M final val |
| G6a | val at 1.5B new tokens | clearly below 302M; bpb improves |
| G6-soup | soup vs last checkpoint | soup wins or ties, else keep last |
| G6b | code anneal val + FIM probe | code val improves, FIM 25–40% |
| G6-agent | agent SFT on 585M | 45–60% bench (vs 25–35% at 302M) |

If G6a fails, do not pour more GPU hours in: reduce LR (5e-5), verify the
duplication scaling, and re-run 200M tokens before deciding.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| Duplication damages the model | 0.5 scaling on duplicated output projections; loss check; short LR warmup |
| 585M too slow on T4 | measure first 50 steps; fallback batch 1 × 32, block 512 |
| OOM with grad checkpointing | 8-bit Adam, no EMA, checkpoint every block, expandable segments |
| Repetition of Stage-5 data | only 1.5B of 3B (0.5 epoch); anneal uses fresh code data |
| HF uploads fail mid-run | per-save retries; resume from the newest checkpoint on the Hub |
| Upscaled model still weak | gate decides; 302M remains the shipping model |
| Disk full | periodic checkpoints pruned to the last 2; fp16 only |

---

## 8. Cost and timeline

| Item | GPU hours |
|---|---|
| Stage 6a (1.5B tokens) | ~64 |
| Stage 6b anneal (0.4B) | ~17 |
| Agent + Studio SFT | ~6 |
| Expert iteration | ~10 |
| **Total after Stage 5** | **~97 h** ≈ 1.6 weeks of the 60 h/week pool |

Dates (assuming Stage 5 ends Dec 21): upscale Dec 24, run Dec 25–Jan 4, anneal
Jan 5–6, SFT Jan 7–8, report Jan 12.

---

## 9. Non-goals

- No 1B run (measured ~500 tok/s → not viable on T4).
- No architecture change during the run (same width, same tokenizer).
- No tokenizer change (would invalidate the base).
- No silent replacement of the 302M chat model; the 585M is a new repo.
