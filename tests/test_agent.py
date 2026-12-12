"""Tests for the SILK agent harness (no model required)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from silk.agent.demo import PATCH, run_demo
from silk.agent.diff import PatchError, apply_patch
from silk.agent.index import RepoIndex
from silk.agent.protocol import parse_reply
from silk.agent.sandbox import Sandbox, SandboxError
from silk.agent.tools import Toolbox

TOOLS = ["read_file", "write_file", "apply_patch", "run", "finish"]


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / ".git").mkdir()
        (self.root / "a.txt").write_text("hello", encoding="utf-8")
        self.sb = Sandbox(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_ok(self) -> None:
        self.assertEqual(self.sb.read_text("a.txt"), "hello")

    def test_escape_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sb.resolve("../outside.txt")

    def test_absolute_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sb.resolve(str(self.root / "a.txt"))

    def test_protected_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sb.resolve(".git/config")

    def test_command_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sb.run("rm -rf .")

    def test_shell_meta_rejected(self) -> None:
        with self.assertRaises(SandboxError):
            self.sb.run("python -c print(1) > out.txt")

    def test_python_run(self) -> None:
        result = self.sb.run([sys.executable, "-c", "print(6 * 7)"])
        self.assertTrue(result.ok)
        self.assertIn("42", result.output)


class ProtocolTests(unittest.TestCase):
    def test_tool(self) -> None:
        reply = parse_reply('<tool>{"name": "read_file", "args": {"path": "x"}}</tool>', TOOLS)
        self.assertEqual(reply.kind, "tool")
        self.assertEqual(reply.name, "read_file")
        self.assertEqual(reply.args["path"], "x")

    def test_final(self) -> None:
        self.assertEqual(parse_reply("<final>done</final>", TOOLS).text, "done")

    def test_unknown_tool(self) -> None:
        reply = parse_reply('<tool>{"name": "readfile", "args": {}}</tool>', TOOLS)
        self.assertEqual(reply.kind, "invalid")
        self.assertIn("read_file", reply.error)

    def test_bad_json(self) -> None:
        self.assertEqual(parse_reply('<tool>{"name": }</tool>', TOOLS).kind, "invalid")

    def test_both_blocks(self) -> None:
        reply = parse_reply('<tool>{"name": "finish", "args": {}}</tool><final>x</final>', TOOLS)
        self.assertEqual(reply.kind, "invalid")

    def test_empty(self) -> None:
        self.assertEqual(parse_reply("", TOOLS).kind, "invalid")


class DiffTests(unittest.TestCase):
    def test_apply(self) -> None:
        old = "def add(a, b):\n    return a - b\n\ndef mul(a, b):\n    return a * b\n"
        new = apply_patch(old, PATCH)
        self.assertIn("return a + b", new)
        self.assertNotIn("a - b", new)

    def test_mismatch(self) -> None:
        with self.assertRaises(PatchError):
            apply_patch("def other():\n    return 0\n", PATCH)


class IndexTests(unittest.TestCase):
    def test_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pkg").mkdir()
            (root / "pkg" / "mod.py").write_text(
                "import os\n\nclass C:\n    pass\n\ndef helper(x, y=2):\n    return x + y\n",
                encoding="utf-8",
            )
            idx = RepoIndex.build(root)
            self.assertIn("helper(x, y=2)", idx.map_text())
            self.assertEqual(idx.find("helper")[0][0], "pkg/mod.py")
            self.assertIn("class C", idx.outline("pkg/mod.py"))


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "x.py").write_text("def f():\n    return 1\n", encoding="utf-8")
        self.tb = Toolbox(self.root, mode="auto")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_read_numbered(self) -> None:
        out = self.tb.execute("read_file", {"path": "x.py"})
        self.assertIn("1| def f():", out)

    def test_edit_unique(self) -> None:
        out = self.tb.execute("edit_file", {"path": "x.py", "old": "return 1", "new": "return 2"})
        self.assertIn("edited", out)
        self.assertEqual((self.root / "x.py").read_text(), "def f():\n    return 2\n")

    def test_edit_ambiguous(self) -> None:
        (self.root / "y.py").write_text("a = 1\na = 1\n", encoding="utf-8")
        out = self.tb.execute("edit_file", {"path": "y.py", "old": "a = 1", "new": "a = 2"})
        self.assertIn("appears 2 times", out)

    def test_edit_syntax_rejected(self) -> None:
        out = self.tb.execute("edit_file", {"path": "x.py", "old": "return 1", "new": "return ("})
        self.assertIn("ERROR", out)
        self.assertIn("return 1", (self.root / "x.py").read_text())

    def test_search(self) -> None:
        out = self.tb.execute("search", {"pattern": "return 1", "include": "*.py"})
        self.assertIn("x.py:2", out)

    def test_escape_read(self) -> None:
        out = self.tb.execute("read_file", {"path": "../x.py"})
        self.assertIn("DENIED", out)

    def test_suggest_denies_write(self) -> None:
        tb = Toolbox(self.root, mode="suggest")
        out = tb.execute("write_file", {"path": "new.py", "content": "x = 1\n"})
        self.assertIn("DENIED", out)
        self.assertFalse((self.root / "new.py").exists())


class DemoTests(unittest.TestCase):
    def test_scripted_demo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            code = run_demo(root, verbose=False)
            self.assertEqual(code, 0)
            self.assertIn("return a + b", (root / "calc.py").read_text())
            import json

            records = [
                json.loads(line)
                for line in (root / ".silk" / "agent.log").read_text().splitlines()
                if line.strip()
            ]
            observations = [r.get("observation", "") for r in records]
            self.assertTrue(any(o.startswith("exit=0") for o in observations))


if __name__ == "__main__":
    unittest.main()
