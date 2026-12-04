# ═══════════════════════════════════════════════════════════════════════
# SILK Stage 3 — rebalance + code + math, context 512 -> 1024
# Paste this whole cell into a Kaggle notebook (GPU T4 x2, Internet ON),
# then Save Version -> Save & Run All.
#
# Resumes from the HF checkpoint (step 45000) and trains to step 57000 on a
# fresh 400 MB mix. Safe to re-run: it resumes from wherever it stopped and
# always targets the same absolute step.
# ═══════════════════════════════════════════════════════════════════════

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

# HF_TOKEN must be set in Kaggle Secrets or environment; DO NOT hardcode here.

REPO = "/kaggle/working/Silk-Model"
URL = "https://github.com/alphatrading782-source/Silk-Ai-Model.git"
HF_REPO = "alphatrading2/silk-model"
OUT_DIR = "silk_data_cpularge"
DATA = "data/stage3_mix.txt"
TARGET_STEP = 57000  # absolute step to stop at (45000 + 12000)

# ── 1. Repo + deps ────────────────────────────────────────────────────
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "-b", "training-clean", URL, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull", "--ff-only"], check=False)
os.chdir(REPO)
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".", "-q"], check=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets", "tqdm"],
    check=True,
)

# ── 2. Build the Stage 3 mix (fresh tokens: skips what Stages 1-2 used) ─
if not os.path.exists(DATA) or os.path.getsize(DATA) < 350_000_000:
    print("[*] Building Stage 3 mix (~400 MB)...", flush=True)
    subprocess.run([sys.executable, "-m", "silk.prepare_stage3", "--out", DATA, "--force"], check=True)
else:
    print(f"[OK] Using existing {DATA} ({os.path.getsize(DATA) / 1e6:.0f} MB)", flush=True)

# ── 3. Restore checkpoint from HF ─────────────────────────────────────
ckpt_file = Path(OUT_DIR) / "silk_model.pt"
if not ckpt_file.exists():
    print("[*] Restoring checkpoint from HF...", flush=True)
    snapshot_download(HF_REPO, local_dir=OUT_DIR)

payload = torch.load(ckpt_file, map_location="cpu", weights_only=False)
step = payload["train_state"]["step"]
best = payload["train_state"]["best_val_loss"]
print(f"[CHECKPOINT] step={step}  best_val={best:.4f}  block={payload['config']['block_size']}")

if step >= TARGET_STEP:
    print(f"[OK] Already at step {step} >= {TARGET_STEP}; nothing to do.")
    raise SystemExit(0)

print(f"[PLAN] Train {step} -> {TARGET_STEP} ({TARGET_STEP - step} steps) on {DATA}")

# ── 4. Train ──────────────────────────────────────────────────────────
cmd = [
    sys.executable, "-u", "-m", "silk.train_advanced", DATA,
    "--out-dir", OUT_DIR,
    "--preset", "cpu-large",
    "--steps", str(TARGET_STEP),
    "--batch-size", "4", "--grad-accum", "8",
    "--block-size", "1024", "--rope-yarn-factor", "2.0",
    "--lr", "5e-5", "--min-lr", "5e-6", "--warmup", "300",
    "--eval-every", "500", "--eval-batches", "200",
    "--log-every", "100", "--save-every", "2000",
    "--device", "cuda", "--seed", "42",
    "--hf-repo", HF_REPO,
    "--hf-token", os.environ.get("HF_TOKEN"),
    "--resume",
]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, check=False)
