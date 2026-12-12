"""End-to-end scripted demo: the harness fixes a real failing test with no model.

Run:
    python -m silk.agent.cli --demo
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import List, Optional

from .loop import AgentLoop
from .tools import Toolbox

CALC = """def add(a, b):
    return a - b

def mul(a, b):
    return a * b
"""

TEST = """import unittest

from calc import add, mul


class TestCalc(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)

    def test_mul(self):
        self.assertEqual(mul(2, 3), 6)


if __name__ == "__main__":
    unittest.main()
"""

PATCH = """--- a/calc.py
+++ b/calc.py
@@ -1,4 +1,4 @@
 def add(a, b):
-    return a - b
+    return a + b
 
 def mul(a, b):
"""


def make_demo_repo(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "calc.py").write_text(CALC, encoding="utf-8")
    tests = root / "tests"
    tests.mkdir(exist_ok=True)
    (tests / "test_calc.py").write_text(TEST, encoding="utf-8")
    (root / "README.md").write_text(
        "# demo project\n\n`calc.add` is broken; the test expects 2 + 3 == 5.\n",
        encoding="utf-8",
    )


class ScriptedPolicy:
    """A deterministic 'model' used to test the loop without model quality."""

    def __init__(self, steps: List[str]) -> None:
        self.steps = list(steps)

    def __call__(self, prompt: str) -> str:
        if not self.steps:
            return "<final>Stopped: script exhausted.</final>"
        return self.steps.pop(0)


def demo_steps() -> List[str]:
    call = {"name": "apply_patch", "args": {"path": "calc.py", "patch": PATCH}}
    return [
        '<tool>{"name": "read_file", "args": {"path": "calc.py"}}</tool>',
        f"<tool>{json.dumps(call)}</tool>",
        '<tool>{"name": "run_tests", "args": {"path": "tests"}}</tool>',
        "<final>Fixed add(): it subtracted instead of adding. Both tests pass.</final>",
    ]


def run_demo(workdir: Optional[Path] = None, *, verbose: bool = True) -> int:
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="silk_demo_")
        root = Path(tmp.name)
    else:
        tmp = None
        root = Path(workdir)
    make_demo_repo(root)

    toolbox = Toolbox(root, mode="auto")
    loop = AgentLoop(ScriptedPolicy(demo_steps()), toolbox, max_steps=8)
    result = loop.run("fix the failing test in tests/test_calc.py")

    if verbose:
        print(f"[demo] repo: {root}")
        print(f"[demo] success={result.success} steps={result.steps} reason={result.stopped_reason}")
        print(f"[demo] files changed: {result.files_changed}")
        print(f"[demo] final: {result.final}")
        print(f"[demo] log: {root / '.silk' / 'agent.log'}")
        tail = [l for l in result.transcript.splitlines() if l.startswith("OBSERVATION:")]
        if tail:
            print(f"[demo] last observation: {tail[-1][:300]}")

    ok = result.success and "calc.py" in result.files_changed
    if tmp is not None:
        tmp.cleanup()
    return 0 if ok else 1
