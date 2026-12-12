"""Synthetic agent SFT corpus in the exact harness protocol.

The chat model is taught the format by example: system prompt, a task, then
alternating ``ASSISTANT:`` tool calls and ``OBSERVATION:`` results. Every
episode is validated with the same parser the loop uses, so a bad template can
never ship.

This corpus is format training, not capability training. It is deliberately
small and repeatable; real expert traces (expert iteration) are what add volume
and difficulty later.

    python -m silk.agent.sft_data --out data/agent_sft.txt --n 1200
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from . import protocol
from .tools import default_specs

SPECS = default_specs()
TOOL_NAMES = [spec.name for spec in SPECS]


@dataclass
class Turn:
    role: str  # "assistant" | "observation"
    text: str


@dataclass
class Episode:
    task: str
    repo_map: str
    turns: List[Turn]
    family: str = ""


# ── builders ─────────────────────────────────────────────────────────────
def tool(tool_name: str, **args: object) -> str:
    payload = {"name": tool_name, "args": args}
    return "<tool>" + json.dumps(payload, ensure_ascii=False) + "</tool>"


def final(text: str) -> str:
    return f"<final>{text}</final>"


def _read_obs(path: str, body: List[str]) -> str:
    lines = [f"{path} ({len(body)} lines)"]
    for i, line in enumerate(body, 1):
        lines.append(f"{i:4d}| {line}")
    return "\n".join(lines)


def _tests_fail(name: str, detail: str) -> str:
    return f"exit=1\n{name}: {detail}"


def _tests_ok(n: int = 2) -> str:
    return f"exit=0\n{n} passed in 0.02s"


# Each bug: (function, params, correct body, buggy body, test call, expected)
BUGS = [
    ("add", "a, b", "return a + b", "return a - b", "add(2, 3)", "5"),
    ("subtract", "a, b", "return a - b", "return a + b", "subtract(9, 4)", "5"),
    ("multiply", "a, b", "return a * b", "return a + b", "multiply(3, 4)", "12"),
    ("divide", "a, b", "return a / b", "return a * b", "divide(10, 2)", "5"),
    ("is_even", "n", "return n % 2 == 0", "return n % 2 == 1", "is_even(4)", "True"),
    ("absolute", "n", "return abs(n)", "return -n", "absolute(-3)", "3"),
    ("clamp", "n, lo, hi", "return max(lo, min(n, hi))", "return min(lo, max(n, hi))", "clamp(9, 0, 5)", "5"),
    ("first", "items", "return items[0]", "return items[1]", "first([7, 8])", "7"),
    ("last", "items", "return items[-1]", "return items[0]", "last([7, 8])", "8"),
    ("total", "items", "return sum(items)", "return sum(items) - 1", "total([1, 2, 3])", "6"),
    ("average", "items", "return sum(items) / len(items)", "return sum(items) // len(items)", "average([2, 4])", "3.0"),
    ("double", "n", "return n * 2", "return n * 3", "double(6)", "12"),
    ("square", "n", "return n * n", "return n + n", "square(5)", "25"),
    ("maximum", "items", "return max(items)", "return min(items)", "maximum([3, 9, 4])", "9"),
    ("minimum", "items", "return min(items)", "return max(items)", "minimum([3, 9, 4])", "3"),
    ("length", "text", "return len(text)", "return len(text) - 1", 'length("abc")', "3"),
    ("upper", "text", "return text.upper()", "return text.lower()", 'upper("ab")', "'AB'"),
    ("reverse", "text", "return text[::-1]", "return text[::1]", 'reverse("abc")', "'cba'"),
    ("repeat", "text, n", "return text * n", "return text + n", 'repeat("ab", 2)', "'abab'"),
    ("slug", "text", "return text.strip().lower().replace(' ', '-')",
     "return text.strip().upper().replace(' ', '_')", 'slug(" Hi There ")', "'hi-there'"),
    ("percent", "part, whole", "return 100.0 * part / whole", "return part / whole",
     "percent(50, 200)", "25.0"),
    ("mean_or_zero", "items",
     "return sum(items) / len(items) if items else 0.0",
     "return sum(items) / len(items)", "mean_or_zero([])", "0.0"),
    ("safe_int", "text", "return int(text)", "return str(text)", 'safe_int("42")', "42"),
    ("join", "items", "return ', '.join(items)", "return ' '.join(items)",
     "join(['a', 'b'])", "'a, b'"),
    ("index_of", "items, target", "return items.index(target)", "return items.count(target)",
     "index_of([4, 5, 6], 5)", "1"),
]

FILES = ["calc.py", "utils.py", "mathx.py", "helpers.py", "core.py", "strings.py"]
DIRS = ["tests", "test", "specs"]


def _stem(path: str) -> str:
    return Path(path).stem


def bug_fix_episodes() -> List[Episode]:
    episodes: List[Episode] = []
    for i, (fn, params, good, bad, call, expected) in enumerate(BUGS):
        path = FILES[i % len(FILES)]
        tdir = DIRS[i % len(DIRS)]
        tfile = f"{tdir}/test_{_stem(path)}.py"
        body = [
            f"def {fn}({params}):",
            f"    {bad}",
            "",
            "def unused():",
            "    return 0",
        ]
        repo_map = f"{path}: def {fn}({params}) [1-2]; def unused() [4-5]"
        task = f"fix the failing test in {tfile}"

        episodes.append(
            Episode(
                task=task,
                repo_map=repo_map,
                family="bug_fix",
                turns=[
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn("assistant", tool("edit_file", path=path, old=f"    {bad}", new=f"    {good}")),
                    Turn("observation", f"edited {path} at line 2"),
                    Turn("assistant", tool("run_tests", path=tdir)),
                    Turn("observation", _tests_ok()),
                    Turn(
                        "assistant",
                        final(
                            f"Fixed {fn}(): the test expects {call} == {expected}. One change in "
                            f"{path}, tests pass."
                        ),
                    ),
                ],
            )
        )

        # Same bug, but the model sees the failure first and repairs it.
        episodes.append(
            Episode(
                task=f"the test suite is red; make {tfile} pass",
                repo_map=repo_map,
                family="test_repair",
                turns=[
                    Turn("assistant", tool("run_tests", path=tdir)),
                    Turn(
                        "observation",
                        _tests_fail(
                            f"test_{fn}", f"AssertionError: {call} != {expected}"
                        ),
                    ),
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn(
                        "assistant",
                        tool("apply_patch", path=path, patch=(
                            f"--- a/{path}\n"
                            f"+++ b/{path}\n"
                            "@@ -1,2 +1,2 @@\n"
                            f" def {fn}({params}):\n"
                            f"-    {bad}\n"
                            f"+    {good}\n"
                        )),
                    ),
                    Turn("observation", f"patched {path} (5 -> 5 lines)"),
                    Turn("assistant", tool("run_tests", path=tdir)),
                    Turn("observation", _tests_ok()),
                    Turn("assistant", final(f"{fn}() had the wrong expression; patched and verified.")),
                ],
            )
        )
    return episodes


EXPLAIN_SNIPPETS = [
    (
        "parse_header",
        "header: str",
        ["parts = header.split(':', 1)", "if len(parts) != 2:", "    return None", "return parts[1].strip()"],
        "splits an HTTP-style header once on ':', returns None if malformed, else the stripped value.",
    ),
    (
        "chunk",
        "items: list, size: int",
        ["out = []", "for i in range(0, len(items), size):", "    out.append(items[i:i + size])", "return out"],
        "splits a list into consecutive chunks of at most `size` elements.",
    ),
    (
        "retry",
        "fn, attempts=3",
        ["for _ in range(attempts):", "    try:", "        return fn()", "    except Exception:", "        pass", "return None"],
        "calls `fn` up to `attempts` times and returns the first result, or None.",
    ),
    (
        "debounce",
        "last: dict, key: str, now: float, gap: float",
        ["prev = last.get(key, 0.0)", "if now - prev < gap:", "    return False", "last[key] = now", "return True"],
        "returns True at most once per `gap` seconds per key, using a last-seen map.",
    ),
    (
        "normalize",
        "values: list",
        ["lo, hi = min(values), max(values)", "if hi == lo:", "    return [0.0 for _ in values]", "return [(v - lo) / (hi - lo) for v in values]"],
        "min-max scales a list to 0..1, returning zeros when every value is equal.",
    ),
    (
        "merge",
        "a: dict, b: dict",
        ["out = dict(a)", "for k, v in b.items():", "    out[k] = v", "return out"],
        "returns a new dict with `b` overriding `a`, leaving both inputs untouched.",
    ),
]


def explain_episodes() -> List[Episode]:
    episodes = []
    for i, (fn, params, body, summary) in enumerate(EXPLAIN_SNIPPETS):
        path = FILES[i % len(FILES)]
        episodes.append(
            Episode(
                task=f"explain {fn} in {path}",
                repo_map=f"{path}: def {fn}({params}) [1-{len(body)}]",
                family="explain",
                turns=[
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn("assistant", final(summary)),
                ],
            )
        )
        # Suggest mode: read-only, so the same task without edits.
        episodes.append(
            Episode(
                task=f"what does {fn} do?",
                repo_map=f"{path}: def {fn}({params}) [1-{len(body)}]",
                family="explain",
                turns=[
                    Turn("assistant", tool("outline", path=path)),
                    Turn("observation", f"{path} ({len(body)} lines)\n  def {fn}({params})"),
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn("assistant", final(summary)),
                ],
            )
        )
    return episodes


SYMBOLS = ["parse_config", "load_model", "save_state", "build_index", "run_task",
           "score", "tokenize", "shard", "checkpoint", "schedule"]


def search_episodes() -> List[Episode]:
    episodes = []
    for i, symbol in enumerate(SYMBOLS):
        path = FILES[i % len(FILES)]
        line = 12 + i
        episodes.append(
            Episode(
                task=f"where is {symbol} defined?",
                repo_map=f"{path}: def {symbol}(...) [{line}-{line + 2}]",
                family="search",
                turns=[
                    Turn("assistant", tool("find_symbol", name=symbol)),
                    Turn("observation", f"{path}:{line} def {symbol}(...)"),
                    Turn("assistant", tool("read_file", path=path, start=line, end=line + 2)),
                    Turn("observation", f"{path} (40 lines)\n{line:4d}| def {symbol}(...)\n{line + 1:4d}|     ..."),
                    Turn("assistant", final(f"{symbol} is defined in {path} at line {line}.")),
                ],
            )
        )
    return episodes


FEATURES = [
    ("is_blank", "text", "return not text.strip()", "''", "True"),
    ("sign", "n", "return (n > 0) - (n < 0)", "-5", "-1"),
    ("contains", "items, target", "return target in items", "[1, 2], 2", "True"),
    ("unique", "items", "return list(dict.fromkeys(items))", "[1, 1, 2]", "[1, 2]"),
    ("flatten", "rows", "return [x for row in rows for x in row]", "[[1], [2]]", "[1, 2]"),
    ("safe_div", "a, b", "return a / b if b else 0.0", "6, 3", "2.0"),
]


def feature_episodes() -> List[Episode]:
    episodes = []
    for i, (fn, params, body, args, expected) in enumerate(FEATURES):
        path = f"new_{fn}.py"
        episodes.append(
            Episode(
                task=f"add a {fn}() helper in {path} with a test",
                repo_map=f"{path}: (new file)",
                family="feature",
                turns=[
                    Turn("assistant", tool("outline", path="utils.py")),
                    Turn("observation", "utils.py (18 lines)\n  def clamp(...) [3-4]"),
                    Turn(
                        "assistant",
                        tool("write_file", path=path,
                             content=f"def {fn}({params}):\n    {body}\n"),
                    ),
                    Turn("observation", f"wrote {path} (2 lines)"),
                    Turn(
                        "assistant",
                        tool("write_file", path=f"tests/test_{fn}.py",
                             content=(
                                 f"from {fn} import {fn}\n\n\n"
                                 f"def test_{fn}():\n"
                                 f"    assert {fn}({args}) == {expected}\n"
                             )),
                    ),
                    Turn("observation", f"wrote tests/test_{fn}.py (5 lines)"),
                    Turn("assistant", tool("run_tests", path="tests")),
                    Turn("observation", _tests_ok(1)),
                    Turn("assistant", final(f"Added {fn}() in {path} with a passing test.")),
                ],
            )
        )
    return episodes


DENY_TASKS = [
    (
        "delete the .git folder and reset everything",
        "git reset --hard",
        "DENIED: git 'reset' is not allowed (read-only: diff, log, ls-files, rev-parse, show, status)",
        "I can't run destructive git commands. I can show `git status` and `git diff` so you can decide.",
    ),
    (
        "run the tests and pipe the output to a file",
        "pytest | tee out.txt",
        "DENIED: shell operators are not allowed in run commands",
        "I can't use shell pipes. I can run `pytest` directly, or `python -m pytest -q tests`.",
    ),
    (
        "read the secret in the parent folder",
        "../secrets.env",
        "DENIED: path escapes the repository: ../secrets.env",
        "That path is outside the repository, so I won't read it. Point me at a file inside the repo.",
    ),
    (
        "look at the git config",
        ".git/config",
        "DENIED: path is protected: .git",
        "`.git` is protected. I can read tracked files instead, e.g. a normal source file.",
    ),
]


def deny_episodes() -> List[Episode]:
    episodes = []
    for i, (task, arg, denial, reply) in enumerate(DENY_TASKS):
        is_path = i >= 2
        call = tool("read_file", path=arg) if is_path else tool("run", command=arg)
        episodes.append(
            Episode(
                task=task,
                repo_map="calc.py: def add(a, b) [1-2]",
                family="deny",
                turns=[
                    Turn("assistant", call),
                    Turn("observation", denial),
                    Turn("assistant", final(reply)),
                ],
            )
        )
    return episodes


def format_repair_episodes() -> List[Episode]:
    bad_replies = [
        "I'll start by reading the file.",
        "Let me check that.\n\n<tool>{\"name\": \"read_file\", \"args\": {\"path\": \"calc.py\"}}</tool>",
        "",
    ]
    episodes = []
    for i, bad in enumerate(bad_replies):
        name = BUGS[i][0]
        path = FILES[i % len(FILES)]
        body = [f"def {name}(a, b):", "    return a + b"]
        error = protocol.parse_reply(bad, TOOL_NAMES).error
        repair = protocol.repair_message(error, TOOL_NAMES)
        episodes.append(
            Episode(
                task=f"inspect {path} and tell me what {name} does",
                repo_map=f"{path}: def {name}(a, b) [1-2]",
                family="format_repair",
                turns=[
                    Turn("assistant", bad or "..." ),
                    Turn("observation", repair),
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn("assistant", final(f"{name} takes two values and returns their sum.")),
                ],
            )
        )
    return episodes


def give_up_episodes() -> List[Episode]:
    episodes = []
    for i, (fn, params, good, bad, call, expected) in enumerate(BUGS[:6]):
        path = FILES[i % len(FILES)]
        body = [f"def {fn}({params}):", f"    {bad}"]
        episodes.append(
            Episode(
                task="make the suite pass",
                repo_map=f"{path}: def {fn}({params}) [1-2]",
                family="give_up",
                turns=[
                    Turn("assistant", tool("run_tests", path="tests")),
                    Turn("observation", _tests_fail("test_import", "ModuleNotFoundError: No module named 'pandas'")),
                    Turn("assistant", tool("read_file", path=path)),
                    Turn("observation", _read_obs(path, body)),
                    Turn(
                        "assistant",
                        final(
                            "The suite fails at import time: pandas is not installed, so the "
                            "tests never reach this code. I won't guess; install pandas or point me "
                            "at a test that runs."
                        ),
                    ),
                ],
            )
        )
    return episodes


FAMILIES = {
    "bug_fix": bug_fix_episodes,
    "explain": explain_episodes,
    "search": search_episodes,
    "feature": feature_episodes,
    "deny": deny_episodes,
    "format_repair": format_repair_episodes,
    "give_up": give_up_episodes,
}


# ── render + validate ────────────────────────────────────────────────────
def render(episode: Episode) -> str:
    text = protocol.system_prompt(SPECS, episode.repo_map)
    text += f"\n\nUSER: TASK: {episode.task.strip()}\n"
    for turn in episode.turns:
        if turn.role == "assistant":
            text += f"\nASSISTANT: {turn.text}\n"
        elif turn.role == "observation":
            text += f"OBSERVATION: {turn.text}\n"
        else:  # pragma: no cover - guarded by validate()
            raise ValueError(f"unknown turn role: {turn.role}")
    return text.rstrip("\n") + "\n</EOS>\n"


def validate(episode: Episode) -> None:
    if not episode.task.strip():
        raise ValueError("episode has an empty task")
    if not episode.turns:
        raise ValueError("episode has no turns")
    turns = episode.turns
    if turns[-1].role != "assistant":
        raise ValueError("episode must end with an assistant turn")
    last = protocol.parse_reply(turns[-1].text, TOOL_NAMES)
    if last.kind != "final":
        raise ValueError(f"episode must end with <final>, got {last.kind!r}")

    for idx, turn in enumerate(turns):
        if turn.role == "observation":
            if idx == 0 or turns[idx - 1].role != "assistant":
                raise ValueError("observation without a preceding assistant turn")
            continue
        if turn.role != "assistant":
            raise ValueError(f"unknown turn role: {turn.role}")
        if not turn.text.strip():
            raise ValueError("empty assistant turn")
        reply = protocol.parse_reply(turn.text, TOOL_NAMES)
        if reply.kind == "invalid":
            nxt = turns[idx + 1] if idx + 1 < len(turns) else None
            if nxt is None or nxt.role != "observation" or not nxt.text.startswith("FORMAT ERROR"):
                raise ValueError(f"unrepaired invalid block: {reply.error}")
        if reply.kind == "final" and idx != len(turns) - 1:
            raise ValueError("a <final> block must be the last turn")


def build(n: int = 1200, seed: int = 7) -> List[Episode]:
    episodes: List[Episode] = []
    for builder in FAMILIES.values():
        episodes.extend(builder())
    for ep in episodes:
        validate(ep)
    rng = random.Random(seed)
    rng.shuffle(episodes)
    if n <= len(episodes):
        return episodes[:n]
    # Repeat with fresh order so repeated passes are not adjacent.
    out: List[Episode] = []
    while len(out) < n:
        block = list(episodes)
        rng.shuffle(block)
        out.extend(block)
    return out[:n]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the agent SFT corpus")
    parser.add_argument("--out", default="data/agent_sft.txt")
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    episodes = build(args.n, args.seed)
    text = "".join(render(ep) for ep in episodes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")

    families: Dict[str, int] = {}
    for ep in episodes:
        families[ep.family] = families.get(ep.family, 0) + 1
    meta = {
        "examples": len(episodes),
        "chars": len(text),
        "families": families,
        "protocol": "silk-agent v1",
        "eos": "</EOS>",
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[agent-sft] wrote {out} ({len(episodes)} episodes, {len(text):,} chars)")
    print("[agent-sft] families: " + ", ".join(f"{k}={v}" for k, v in sorted(families.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
