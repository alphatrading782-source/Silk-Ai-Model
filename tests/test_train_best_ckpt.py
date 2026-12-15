"""The best checkpoint must survive later, worse saves.

Stage 5 lost its best weights (~step 50k) because `silk_model.pt` is rewritten
every `save_every` steps with whatever the weights are at that moment. A run
whose val loss has started to climb therefore overwrites its own best model
within one save interval. `silk_model_best.pt` is the permanent copy; this test
keeps that separation from regressing.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from silk.train_advanced import train_silk_model_advanced


def _corpus() -> str:
    line = "the quick brown fox jumps over the lazy dog. silk learns to code.\n"
    return line * 400


class BestCheckpointTests(unittest.TestCase):
    def test_best_holds_the_minimum_step_not_the_latest(self) -> None:
        # Val improves once (step 2), then drifts up (steps 4, 6 and the final
        # eval). Before the fix, step 6's save overwrote the step-2 best.
        fake_val = iter([3.9, 4.0, 4.2, 4.3])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            data = out / "data"
            data.mkdir(parents=True)
            (data / "corpus.txt").write_text(_corpus(), encoding="utf-8")

            with mock.patch("silk.train_advanced._evaluate", side_effect=lambda *a, **k: next(fake_val)):
                train_silk_model_advanced(
                    data,
                    out,
                    preset="nano",
                    steps=6,
                    batch_size=1,
                    grad_accum_steps=1,
                    block_size=32,
                    lr=1e-3,
                    min_lr=1e-4,
                    warmup_steps=1,
                    eval_every=2,
                    eval_batches=1,
                    log_every=100,
                    save_every=4,
                    seed=0,
                    device="cpu",
                    use_amp=False,
                    use_ema=False,
                )

            rolling = torch.load(out / "silk_model.pt", map_location="cpu", weights_only=False)["train_state"]
            best = torch.load(out / "silk_model_best.pt", map_location="cpu", weights_only=False)["train_state"]

        self.assertEqual(best["step"], 2, "best copy should hold the improving step")
        self.assertAlmostEqual(best["best_val_loss"], 3.9, places=6)
        self.assertEqual(rolling["step"], 6, "rolling copy should hold the latest step")
        self.assertAlmostEqual(rolling["best_val_loss"], 3.9, places=6)


if __name__ == "__main__":
    unittest.main()
