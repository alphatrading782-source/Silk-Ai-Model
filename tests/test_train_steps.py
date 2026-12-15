"""`--steps` must count optimizer updates, not micro-batches.

Before 2026-12-15 the loop treated `step` as one micro-batch and only stepped the
optimizer every `grad_accum` of them. Every Kaggle kernel computed
`steps = tokens / (batch * grad_accum * block)` and passed it as `--steps`, so
with grad_accum 16 the Stage-5 "3.0B tokens" run really saw 146M tokens and the
352-step chat SFT ran 22 updates (about 6% of one epoch). These tests pin the
correct accounting and the legacy-checkpoint conversion on resume.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from silk.model_advanced import SilkLM
from silk.train_advanced import train_silk_model_advanced


def _corpus() -> str:
    line = "the quick brown fox jumps over the lazy dog. silk learns to code.\n"
    return line * 400


def _train(out: Path, **overrides) -> dict:
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "corpus.txt").write_text(_corpus(), encoding="utf-8")
    kwargs = dict(
        preset="nano",
        steps=3,
        batch_size=1,
        grad_accum_steps=4,
        block_size=32,
        lr=1e-3,
        min_lr=1e-4,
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
    kwargs.update(overrides)
    train_silk_model_advanced(data, out, **kwargs)
    return json.loads((out / "train_state.json").read_text())


class StepAccountingTests(unittest.TestCase):
    def test_one_step_is_one_optimizer_update(self) -> None:
        calls = {"forward": 0}
        original_forward = SilkLM.forward

        def counted_forward(self, idx, targets=None):
            calls["forward"] += 1
            return original_forward(self, idx, targets)

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("silk.train_advanced._evaluate", return_value=3.0), \
                mock.patch.object(SilkLM, "forward", counted_forward):
            state = _train(Path(tmp) / "run")

        # 3 optimizer steps x 4 micro-batches each = 12 training forwards.
        self.assertEqual(calls["forward"], 12)
        self.assertEqual(state["step"], 3)
        self.assertEqual(state["step_unit"], "optimizer")
        self.assertEqual(len(state["train_loss_history"]), 3)
        self.assertEqual(len(state["lr_history"]), 3)
        self.assertEqual(len(state["val_loss_history"]), 1)

    def test_legacy_checkpoint_is_converted_from_micro_batches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            # First make a normal 2-update run (grad_accum 1) to get a checkpoint.
            state = _train(out, steps=2, grad_accum_steps=1)
            self.assertEqual(state["step"], 2)

            # Rewrite it to look like a pre-fix checkpoint: no step_unit and a
            # step value in micro-batches (here 32 = 2 updates x accum 16).
            payload_path = out / "silk_model.pt"
            payload = torch.load(payload_path, map_location="cpu", weights_only=False)
            payload["train_state"].pop("step_unit", None)
            payload["train_state"]["step"] = 32
            torch.save(payload, payload_path)
            (out / "train_state.json").write_text(
                json.dumps(payload["train_state"]), encoding="utf-8"
            )

            resumed = _train(
                out,
                steps=4,
                grad_accum_steps=4,
                resume=True,
            )

        self.assertEqual(resumed["step"], 4, "resume should start from 2 updates, not step 32")
        self.assertEqual(len(resumed["train_loss_history"]), 4)
        self.assertEqual(resumed["step_unit"], "optimizer")


if __name__ == "__main__":
    unittest.main()
