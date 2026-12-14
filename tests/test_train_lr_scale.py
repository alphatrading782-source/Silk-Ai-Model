"""Tests for the LR-scale throttle used when a resumed run drifts.

Stage 5 hit a val-loss plateau/upturn around step 48k while train loss kept
falling. The fix is `--lr-scale`, which multiplies both the peak and the floor
of the cosine schedule so the remaining steps run quieter without restarting
from scratch. These tests keep that knob honest.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from silk.train_advanced import train_silk_model_advanced


def _corpus() -> str:
    line = "the quick brown fox jumps over the lazy dog. silk learns to code.\n"
    return line * 400


def _run(out: Path, lr_scale: float) -> list[float]:
    """Train the nano preset for a couple of CPU steps and return its LR history."""
    data = out / "data"
    data.mkdir(parents=True)
    (data / "corpus.txt").write_text(_corpus(), encoding="utf-8")

    train_silk_model_advanced(
        data,
        out,
        preset="nano",
        steps=2,
        batch_size=1,
        grad_accum_steps=1,
        block_size=32,
        lr=1e-3,
        min_lr=1e-4,
        lr_scale=lr_scale,
        warmup_steps=1,
        eval_every=100,
        eval_batches=1,
        log_every=100,
        save_every=100,
        seed=0,
        device="cpu",
        use_amp=False,
        use_ema=False,
    )
    state = json.loads((out / "train_state.json").read_text())
    return list(state["lr_history"])


class LrScaleTests(unittest.TestCase):
    def test_scale_throttles_peak_and_floor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full = _run(root / "full", 1.0)
            half = _run(root / "half", 0.5)

        self.assertEqual(len(full), 2)
        self.assertEqual(len(half), 2)
        for a, b in zip(full, half):
            self.assertAlmostEqual(b, a * 0.5, places=12)

    def test_scale_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _run(Path(tmp) / "bad", 0.0)


if __name__ == "__main__":
    unittest.main()
