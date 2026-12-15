"""Pretrain mixing for SFT: 10% of blocks come from a second corpus.

docs/CHAT_DIAGNOSIS.md found that instruction tuning on a small corpus makes the
model forget general text. `--mix-tokens/--mix-ratio` keeps a fixed fraction of
pretrain blocks in every epoch. These tests pin the sampling contract.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from silk.train_advanced import MixedTokenDataset, ShardedTokenDataset


def _shard(path: Path, token_id: int, tokens: int = 80_000, block: int = 8) -> ShardedTokenDataset:
    np.full(tokens, token_id, dtype=np.uint16).tofile(path)
    return ShardedTokenDataset([path], block_size=block)


class MixedTokenDatasetTests(unittest.TestCase):
    def test_ratio_controls_the_share_of_mix_blocks(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            primary = _shard(root / "primary.bin", 1)
            secondary = _shard(root / "mix.bin", 2)
            mixed = MixedTokenDataset(primary, secondary, 0.1, seed=7)

            n = 4000
            from_mix = sum(1 for i in range(n) if int(mixed[i][0][0]) == 2)
            share = from_mix / n
            self.assertAlmostEqual(share, 0.1, delta=0.02, msg=f"mix share {share:.3f}")
            self.assertEqual(len(mixed), len(primary))

    def test_choice_is_deterministic_for_a_resumed_run(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            mixed = MixedTokenDataset(
                _shard(root / "primary.bin", 1), _shard(root / "mix.bin", 2), 0.5, seed=3
            )
            first = [int(mixed[i][0][0]) for i in range(50)]
            second = [int(MixedTokenDataset(mixed.primary, mixed.secondary, 0.5, seed=3)[i][0][0]) for i in range(50)]
            self.assertEqual(first, second)

    def test_zero_and_one_are_pure_corpora(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            primary = _shard(root / "primary.bin", 1)
            secondary = _shard(root / "mix.bin", 2)
            pure = MixedTokenDataset(primary, secondary, 0.0)
            only_mix = MixedTokenDataset(primary, secondary, 1.0)
            self.assertTrue(all(int(pure[i][0][0]) == 1 for i in range(100)))
            self.assertTrue(all(int(only_mix[i][0][0]) == 2 for i in range(100)))

    def test_ratio_outside_the_unit_interval_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            primary = _shard(root / "primary.bin", 1)
            secondary = _shard(root / "mix.bin", 2)
            with self.assertRaises(ValueError):
                MixedTokenDataset(primary, secondary, 1.5)


if __name__ == "__main__":
    unittest.main()
