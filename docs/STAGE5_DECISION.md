# Stage-5 decision: stop at the best step, then SFT

Date: 2026-12-15. Checkpoints: `alphatrading2/silk-300m` (base), `alphatrading2/silk-300m-chat-v2` (SFT).

## What the numbers said

The Stage-5 run (302M params, 3.0B fresh tokens) was targeted at 107,000 steps.
From step ~50k onward the validation curve turned up and kept climbing:

| Step | Val loss |
|---|---|
| 48,000 | 3.9269 |
| 49,000 | **3.9217** (periodic-eval minimum) |
| 55,000 | 3.9911 |
| 60,000 | 4.0228 |
| 65,000 | 4.0736 |
| 71,000 | 4.1726 |

Train loss over the same stretch fell to **2.44**. A widening train/val gap with
rising val loss is the signature of memorising the training shards, not of
learning general text. The LR throttle (`--lr-scale 0.6`, applied when the first
upturn appeared at ~48k) slowed the drift but did not reverse it.

The run reached **step 71,360** when its last Kaggle session ended. Extending to
107,000 would have cost roughly another **30 GPU-hours** and, on this curve,
produced a *worse* held-out model.

## The checkpoint bug that lost the best weights

`silk_model.pt` is rewritten every `save_every` (500) steps with whatever the
weights are at that moment. The trainer's "best" pointer was only a number in
`train_state.json`: the 3.9217 weights were overwritten 500 steps later by a
worse model. The Stage-5 archive therefore only had the 71,360 model.

Fix (`silk/train_advanced.py`, `tests/test_train_best_ckpt.py`):

- a new best is written to `silk_model_best.pt` and mirrored to the Hub;
- the rolling `silk_model.pt` keeps doing its job (fast resume);
- the two files are now distinct, so a drifting run cannot destroy its peak.

## Recovered weights

The Hub keeps file history. The last checkpoint uploaded *before* the best
weights were overwritten is commit `58dc6f6` (`silk_model.pt`, step 60,992,
recorded best val 3.9187 — the EMA-free final eval at 60,512). Those weights are
downloaded to `imported/recovered/silk_step60512.pt` and promoted to
`alphatrading2/silk-300m` main, with the old 71,360 commit preserved in history.

## Why SFT now

The base is not the bottleneck any more in the way it was for Stage 4b
(`docs/CHAT_DIAGNOSIS.md`): it has seen ~3.5B tokens (≈11.5 tokens/parameter)
instead of 491M. The remaining budget buys more as one clean SFT pass than as
30 GPU-hours of pretraining that the val curve says is counter-productive.

Plan:

1. Chat SFT v2 on the recovered base, one epoch, lr 1e-5, **10% Stage-5
   pretrain blocks mixed into every epoch** (new `--mix-tokens/--mix-ratio`),
   fresh repo `silk-300m-chat-v2`, best checkpoint kept separately.
2. Gate: 50 held-out prompts, hand-scored (grammar ≥80%, on-topic ≥50%, no
   4-gram loops, ≥10/50 simple facts).
3. If the gate fails, the next lever is the 585M upscale with the same corpus,
   not more steps on the 302M model.

Continuing Stage-5 is still possible and non-destructive:

```
python -m silk.train_advanced . --out-dir <dir> ... --steps 107000 --resume
```

The repaired best-checkpoint logic means a resumed run can no longer lose its
peak, and a fresh 3B-token mix (or a lower LR) would be the sensible way to do
it if the SFT gate shows a knowledge gap rather than a formatting gap.
