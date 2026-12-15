# Training accounting correction (2026-12-15)

Two bugs were found while evaluating chat SFT v2 and the Stage-5 "best" checkpoint.
Neither is a data-loss issue; nothing was deleted.

## 1. `--steps` counted micro-batches, not optimizer updates

`silk/train_advanced.py` looped `for step in range(start_step + 1, steps + 1)`
over *micro-batches* and ran `optimizer.step()` only when
`step % grad_accum_steps == 0`. `state.step` recorded that micro-batch counter.
Every Kaggle kernel computed its plan assuming one "step" was one optimizer
update of `batch_size × grad_accum × block_size` tokens, then passed that number
as `--steps`. With `--batch-size 2 --grad-accum 16` this ran **16× fewer
optimizer updates and tokens than planned**:

| Run | `--steps` reached | optimizer updates (= `len(train_loss_history)`) | tokens actually seen | intended |
|---|---|---|---|---|
| Stage-4 base (archived) | 14,992 | 937 | **30.7M** | ~491M |
| Stage-5 best (`silk_step60512.pt`, step 60,992) | 60,992 | 3,812 | **124.9M total** | 3B+ |
| Stage-5 end (`silk_step71360.pt`, step 71,360) | 71,360 | 4,460 | **146.1M total** | 3.5B |
| Stage-4b chat (`silk-300m-chat`, step 880) | 880 | 55 | **1.8M** (~0.16 epoch) | 2.5 epochs (28.8M) |
| Chat SFT v2 (`silk-300m-chat-v2`, step 352) | 352 | 22 | **0.72M** (~6% of 1 epoch) | 1 epoch (11.5M) |

Evidence: the Hub `train_state.json` for step 60,992 has 3,812
`train_loss_history` entries (one per optimizer update) and 62 evals
(`eval_every=1000` micro-steps); the 71,360 state has 4,460 entries; chat-v2 has
22 entries and LR history of 22 values. The 3.011B-token shard count is real —
the trainer just never got through ~5% of it. So the base has seen ~0.4
tokens/parameter, not the "11.5 tokens/parameter" stated earlier.

### What this changes

- Stage-5's val curve is still real (it bottomed near micro-step 48k = 3,000
  updates / 98M tokens and drifted to 4.17 by 146M tokens), but the conclusion
  "the base is fully trained / move to SFT" is not supported: 125M tokens is
  far below the 3B-token corpus and ~20× below Chinchilla for 302M params.
- Chat SFT v2 barely trained (22 updates). Its val improvement 3.30 → 3.20
  was a 6%-epoch run, not a full-epoch run.
- `--steps` now means optimizer updates; LR schedule, warmup, eval/save/log
  intervals all count optimizer updates. A full SFT epoch is 352 updates.
  Legacy checkpoints (no `step_unit`) are converted on resume using
  `len(train_loss_history)`.

Tests: `tests/test_train_steps.py` (3 updates × 4 micro-batches = 12 forwards;
legacy state conversion), plus the existing train tests.

## 2. Inference prepended an untrained BOS token

Both token streams were built with **EOS (id 2) as the document separator and no
BOS (id 1) at all**:

- Stage-5 `val.bin`: 8,194,123 tokens, 7,000 EOS, **0 BOS**.
- SFT `train.bin` / `val.bin`: 11.5M / 116k tokens, 30,329 / 307 EOS, **0 BOS**.

`chat_local.answer()` and the chat-gate kernel called `tok.encode(text,
add_bos=True)`, so every prompt started with token id 1 — an embedding that was
never trained. The 50-prompt gate therefore measured an off-distribution input.
`chat_local` now defaults to no BOS (`--add-bos` only for legacy byte models);
the gate kernel is updated the same way.

## 3. GPU throughput: bf16 on T4

`autocast(..., dtype=torch.bfloat16)` was hard-coded. Kaggle T4s (SM 7.5) have no
bf16 tensor-core path, which plausibly explains the ~2.7 s per micro-batch.
`silk/train_advanced.py` now uses bf16 only when `torch.cuda.is_bf16_supported()`
and fp16 + GradScaler otherwise (same GradScaler that was already wired up).

## Current state and next

- Base seed remains the recovered best weights (`alphatrading2/silk-300m`
  main, step 60,992); old commits untouched.
- Chat SFT v3 = fresh repo `alphatrading2/silk-300m-chat-v3`, 1 real epoch
  (352 optimizer updates), 10% Stage-5 mix, fp16 on T4. Chat-v2 left as is.
- Local CPU probe on the chat-v2 weights (5 prompts x 80 tokens, 17-93 s per
  generation, `imported/chatv2/probe_bos.txt`) confirms **both** with-BOS and
  no-BOS replies are incoherent — the model was only trained for 22 updates (6%
  of an epoch), so the BOS bug was real but not the only cause. No-BOS replies
  were at least fluent scaffolding rather than broken. This makes the corrected
  full-epoch v3 the deciding test.
- v3 kernel pushed 17:15 PKT (alphatrading782/silk-chat-v3); monitor until first
  checkpoint to verify fp16 throughput and save cadence.
- Re-run the 50-prompt gate without BOS on the v3 result. Expect real
  improvement over the invalid v2 gate, but judge against the base's true
  token budget.
- Then decide on resuming Stage-5 pretraining with the corrected step
  accounting / fp16 throughput rather than jumping to a 585M upscale. The old
  hourly Stage-5 automation is **paused** until that decision (its target of
  107k micro-steps is stale after the step-unit fix).
