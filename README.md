# SILK — a local model and agent, trained from scratch on free hardware

SILK is our own small language model (currently ~302M parameters, 16k BPE)
plus the harness that turns it into a coding/research agent. Everything here
runs **locally**: no cloud inference, no paid GPUs, no card on file. Training
uses free Kaggle T4/CPU sessions; artifacts live on the Hugging Face Hub.

## Start here

| Document | What it covers |
|---|---|
| [`docs/SILK_CAPABILITY_PLAN.md`](docs/SILK_CAPABILITY_PLAN.md) | Honest capability ladder (coding, reasoning), token math, levers, gates |
| [`docs/SILK_AGENT_PLAN.md`](docs/SILK_AGENT_PLAN.md) | Agent runtime, tools, skills, kits, safety layers, self-verification, web, FIM |
| [`docs/SILK_3D_PLAN.md`](docs/SILK_3D_PLAN.md) | "SILK Studio": 3D websites, apps, Godot/three.js games, Blender assets |
| [`docs/STAGE5_PLAN.md`](docs/STAGE5_PLAN.md) | Stage-5 3B-token data mix + pretraining run |
| [`docs/STAGE6_PLAN.md`](docs/STAGE6_PLAN.md) | 585M depth up-scale + continued pretraining + code anneal |
| [`GPU_TRAINING.md`](GPU_TRAINING.md) | Original GPU training notes |
| [`silk/README.md`](silk/README.md) | Package-level notes |

## Status

- **Stage 4 chat SFT** on the 302M base: finishing 880 steps
  (`alphatrading2/silk-300m-chat`).
- **Stage 5 data**: building ~3B BPE tokens into 250M-token parts
  (`alphatrading2/silk-stage5-tokens`).
- **585M up-scale**: verified end-to-end (`silk/upscale.py`); trainer resumes the
  40-layer model and trains.
- **Agent/Studio harness**: planned, implementation next (CPU only).

## Training pipeline

```
Stage 1-3   text corpus + 16k BPE tokenizer + first pretraining runs
Stage 4     300M pretraining to step 14,992 (491M tokens, val 4.7707)
Stage 4b    chat SFT, 30,636 turn-level examples, EOS per reply
Stage 5     3B fresh tokens: FineWeb-Edu 84.7%, code 8%, math 4%, mix 3%, SFT 0.4%
Stage 6     upscale 302M -> 585M (20 -> 40 layers) + 1.5B tokens + code anneal
Post        agent SFT (60-80M tokens), Studio SFT (12-15M tokens), expert iteration
```

## Code map

| Path | Purpose |
|---|---|
| `silk/model_advanced.py` | Model + presets (`silk-300m`, `silk-600m-up`, `silk-1b`) |
| `silk/train_advanced.py` | Trainer: multi-shard memmap, 8-bit Adam, grad checkpointing, HF mirror |
| `silk/tokenizer_bpe.py` | Frozen 16k BPE (`encode_texts`, `eos_id`) |
| `silk/prepare_stage4.py` / `prepare_stage5.py` | Corpus builders (tokenize, split val, upload parts) |
| `silk/upscale.py` | Depth up-scale a checkpoint (Net2Net style) |
| `silk/chat_local.py` | Chat runner for a checkpoint (`--repo`, auto tokenizer, EOS stop) |
| `silk/cli.py`, `agent*.py`, `tools.py`, `memory*.py` | CLI, agent loop, tools, memory |
| `silk/eval_model.py`, `eval_harness.py` | Evaluation helpers |

## Local artifacts

| Path | Contents |
|---|---|
| `data/stage4/` | tokenizer.json, stage3 mix, `train.bin` (2.46 GB), `val.bin` |
| `data/sft_bpe/` | chat SFT shards (`train.bin` 23 MB, `val.bin` 233 KB, meta) |
| `data/sft_mix.txt` | 49.75 MB turn-level chat corpus |
| `data/stage5/` | created by the Stage-5 builder (parts + meta) |
| `checkpoints/`, `silk_data_medium/` | earlier local runs |

## Kaggle kernels

`kaggle/` is gitignored (tokens are embedded) but kept on disk:

| Path | What it runs |
|---|---|
| `kaggle/stage4/` | 300M pretraining (reference pattern) |
| `kaggle/sft300/` | Stage-4b chat SFT |
| `kaggle/tokens5/` | Stage-5 token build (CPU, no GPU quota) |
| `kaggle/stage5/` | Stage-5 pretraining |
| `kaggle/stage6/` | (planned) 585M continued pretraining |

## Hugging Face

| Repo | Contents |
|---|---|
| `alphatrading2/silk-300m` | base checkpoint (step 14,992), `stage4/silk_model.pt` |
| `alphatrading2/silk-300m-chat` | Stage-4b chat checkpoint + `train_state.json` |
| `alphatrading2/silk-stage4-tokens` | tokenizer + Stage-4 shards |
| `alphatrading2/silk-stage5-tokens` | 250M-token uint16 parts + val + meta |
| `alphatrading2/silk-sft-bpe` | chat SFT shards |

## Usage

```powershell
# chat with the local checkpoint
python -m silk.chat_local --repo alphatrading2/silk-300m-chat "hello"

# train / continue (example: Stage 5)
python -m silk.train_advanced . --preset silk-300m --tokens part_00.bin,part_01.bin `
  --val-tokens val.bin --tokenizer tokenizer.json --steps 107000 --resume

# grow the model to 585M
python -m silk.upscale --src silk_model.pt --dst silk_model_up.pt --eval-tokens val.bin

# tests
python -m unittest discover -s tests -v
```

## Rules

- 100% local models; no cloud inference, no Ollama dependency for our checkpoints.
- Never delete user files or checkpoints without explicit approval; archive instead.
- Every capability claim is backed by a reproducible benchmark or evidence log.
- Free tiers only: Kaggle GPU/CPU sessions, Hugging Face public repos.
