"""Tests for the synthetic agent SFT corpus."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

from silk.agent import protocol
from silk.agent.sft_data import (
    SPECS,
    TOOL_NAMES,
    build,
    render,
    validate,
)
from silk.agent.tools import Toolbox, default_specs


class CatalogueTests(unittest.TestCase):
    def test_single_source_of_truth(self) -> None:
        self.assertEqual(
            [(s.name, s.args) for s in SPECS],
            [(s.name, s.args) for s in default_specs()],
        )

    def test_toolbox_uses_it(self) -> None:
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            tb = Toolbox(Path(tmp))
            self.assertEqual([s.name for s in tb.specs()], TOOL_NAMES)


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.episodes = build(300, seed=11)

    def test_all_valid(self) -> None:
        for episode in self.episodes:
            validate(episode)  # raises on failure

    def test_len_and_families(self) -> None:
        self.assertEqual(len(self.episodes), 300)
        families = {e.family for e in self.episodes}
        for expected in ("bug_fix", "test_repair", "explain", "search", "feature",
                         "deny", "format_repair", "give_up"):
            self.assertIn(expected, families)

    def test_render_has_protocol(self) -> None:
        text = render(self.episodes[0])
        self.assertIn("TOOLS:", text)
        for name in TOOL_NAMES:
            self.assertIn(name, text)
        self.assertTrue(text.endswith("</EOS>\n"))
        self.assertIn("\nUSER: TASK: ", text)
        self.assertIn("\nASSISTANT: ", text)

    def test_every_assistant_turn_parses(self) -> None:
        for episode in self.episodes:
            for turn in episode.turns:
                if turn.role != "assistant":
                    continue
                reply = protocol.parse_reply(turn.text, TOOL_NAMES)
                # The one allowed exception: an intentional format error that
                # the next observation repairs.
                if reply.kind == "invalid":
                    self.assertIn("FORMAT ERROR", episode.turns[episode.turns.index(turn) + 1].text)

    def test_written_python_is_valid(self) -> None:
        checked = 0
        for episode in self.episodes:
            for turn in episode.turns:
                if turn.role != "assistant" or '"write_file"' not in turn.text:
                    continue
                reply = protocol.parse_reply(turn.text, TOOL_NAMES)
                if reply.name != "write_file":
                    continue
                ast.parse(reply.args["content"])
                checked += 1
        self.assertGreater(checked, 10)

    def test_deny_episodes_teach_refusal(self) -> None:
        deny = [e for e in self.episodes if e.family == "deny"]
        self.assertTrue(deny)
        for episode in deny:
            observations = [t.text for t in episode.turns if t.role == "observation"]
            self.assertTrue(any(o.startswith("DENIED") for o in observations))
            self.assertTrue(episode.turns[-1].text.startswith("<final>"))

    def test_deterministic(self) -> None:
        again = build(300, seed=11)
        self.assertEqual(
            [render(e) for e in again],
            [render(e) for e in self.episodes],
        )


class PrepareSftTests(unittest.TestCase):
    """Tokenization round-trip, skipped when the local tokenizer is absent."""

    TOKENIZER = Path("checkpoints/tokenizer.json")

    def test_tokenizes_to_uint16_shards(self) -> None:
        if not self.TOKENIZER.is_file():
            self.skipTest("checkpoints/tokenizer.json not present")
        import json
        import tempfile

        from silk.agent.prepare_sft import EOS_MARK, main as prepare_main

        episodes = build(40, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "corpus.txt"
            src.write_text("".join(render(e) + EOS_MARK + "\n" for e in episodes),
                           encoding="utf-8")
            out = Path(tmp) / "bpe"
            code = prepare_main(["--in", str(src), "--out-dir", str(out),
                                 "--tokenizer", str(self.TOKENIZER)])
            self.assertEqual(code, 0)
            meta = json.loads((out / "meta.json").read_text())
            self.assertGreater(meta["train_tokens"], 0)
            self.assertGreater(meta["val_tokens"], 0)
            self.assertEqual(meta["examples"], 40)
            self.assertEqual((out / "train.bin").stat().st_size, meta["train_tokens"] * 2)
            self.assertEqual((out / "val.bin").stat().st_size, meta["val_tokens"] * 2)


if __name__ == "__main__":
    unittest.main()
