# SILK — next 30 days (Dec 12 → Jan 12)

Locked plan. Priorities are ordered: if something slips, cut from the bottom.

1. **585M base + data** (the model)
2. **Agent harness** (the usefulness)
3. **Studio web3d/asset demo** (the wow)
4. **3D game + extra kits** (stretch)

## Status (updated 2026-12-15)

| Item | State | Evidence |
|---|---|---|
| 3B-token Stage-5 corpus | **done** | 13 parts (3.011B tokens), meta + tokenizer + 8.19M-token val on HF |
| Stage-5 pretraining | **stopped at best** | step 60,992 restored as base; val 3.92 (48–49k) → 4.17 (71k), train 2.44 — see `docs/STAGE5_DECISION.md` |
| Best-checkpoint safety | **fixed** | `silk_model_best.pt` written next to the rolling file, `tests/test_train_best_ckpt.py` |
| SFT pretrain mixing | **done** | `--mix-tokens/--mix-ratio` (10% pretrain blocks per epoch), `tests/test_train_mix.py` |
| Chat SFT v2 | **done** | `silk-300m-chat-v2`: 352 steps, best SFT val **3.1985** (1.09 bpb) vs 4.0131 for Stage-4b; gate kernel running |
| Val drift fix | **done** | `--lr-scale 0.6` on the remaining schedule + 120-batch evals (`tests/test_train_lr_scale.py`) |
| Chat SFT diagnosis | **done** | `docs/CHAT_DIAGNOSIS.md`: base too weak (SFT val 4.01, 1.34 bpb) |
| Agent harness v1 | **done** | `silk/agent/`, 33 tests green, `--demo` fixes a test |
| Agent SFT corpus v1 | **done** | `silk/agent/sft_data.py`, 1,200 episodes, 2.29M chars |
| Repo index + diff + retries | **done** | `index.py`, `diff.py`, retry path in `loop.py` |
| Web search + fetch | **done** | `web.py`, `--net`, SSRF guard, injection policy, citation check, 51 tests |
| Canvas images (code-art) | **done** | `silk/canvas/`: deterministic SVG characters, verification, 21 tests |
| Web3D template + verifier | **done** | `templates/web3d-basic`, `silk/studio/`: real headless WebGL check, screenshot |
| Professional site template | **done** | `templates/site-pro`: responsive agency site, passes webcheck (title/viewport/h1/links, no errors) |
| Shopify/commerce plan | **done** | `docs/SHOPIFY_PLAN.md`: architecture, gates, phases, ceilings |

---

## Week 1 · Dec 12–18

| Work | Owner | Done when |
|---|---|---|
| Finish 3B-token Stage-5 corpus | Kaggle CPU | 13 parts + meta on HF |
| Launch Stage-5 302M pretraining (62 GPU-h) | Kaggle T4 | loss curve moving, saves mirrored |
| Diagnose + fix chat SFT (mix pretrain data, LR 1e-5, 1 epoch) | local + GPU | coherent short replies |
| Agent core: protocol, sandbox, tools, loop, CLI | local CPU | scripted demo fixes a test |
| Repo index + unified-diff patch + error retries | local CPU | index/patch/retry tests pass |

## Week 2 · Dec 19–25

| Work | Done when |
|---|---|
| Stage-5 finishes, val + bpb reported | base checkpoint on HF |
| Agent SFT v1 on 302M (~5 GPU-h) | tool-call validity > 90% on 100 turns |
| Skills, kits, approvals, undo | `silk-agent undo` restores a file |
| 40-task agent bench + 30-case red team | report, 0 leaked/escaped |
| Studio `web3d-basic` + `asset-blender` | one command → PNG + preview URL |

## Week 3 · Dec 26–Jan 1

| Work | Done when |
|---|---|
| Upscale 302M → 585M (real checkpoint) | 585.2M params, loads |
| Stage-6 1.5B continued tokens (~64 GPU-h) | val below 302M |
| Godot headless + three.js game template | a level test passes headless |
| 3D episode generator | 10k traces with real outputs |

## Week 4 · Jan 2–8

| Work | Done when |
|---|---|
| Code anneal 0.4B (FIM + commits) | FIM probe improves |
| Agent + Studio SFT on 585M (~6 GPU-h) | 45–60% agent bench |
| Expert iteration round 1 (~10 GPU-h) | +5 points or stopped by gate |
| Chat SFT v2 on 585M | coherent short chat |

## Week 5 · Jan 9–12

| Work | Done when |
|---|---|
| Release checkpoints | `silk-585m`, `silk-585m-chat` |
| Demos recorded | agent fix + 3D page + GLB |
| Report | HumanEval/GSM8K subsets, benches, red team |

---

## Budget

| Job | GPU hours |
|---|---|
| Stage-5 | 62 |
| Stage-6 | 64 |
| Anneal | 17 |
| SFT + expert iteration | ~16 |
| **Total** | **~159 / 260 available** |

## Definition of done (Jan 12)

- 585M base + chat checkpoints on HF, all eval numbers published.
- `silk-agent` fixes a real failing test in a small repo, with evidence.
- `silk-studio` builds a running three.js page and a Blender GLB, with screenshots.
- No cloud calls, no paid resources, nothing outside `D:\Silk` + HF/Kaggle.

## Explicit non-goals this month

- Matching frontier chat/reasoning (physically impossible on 16 GB T4).
- Photoreal 3D, Unity/Unreal, full-app generation.
- Deleting or rewriting existing user files; every write is confirmable/undoable.
