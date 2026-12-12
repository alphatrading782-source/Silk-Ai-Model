"""Unified-diff parsing and application (small, dependency-free).

The agent edits code with patches rather than whole-file rewrites: fewer tokens,
smaller mistakes, and a diff that can be shown, archived, and undone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    """Raised when a patch does not apply to the current file."""


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    lines: List[str] = field(default_factory=list)


def parse_patch(patch: str) -> List[Hunk]:
    hunks: List[Hunk] = []
    current: Hunk | None = None
    for line in patch.replace("\r\n", "\n").rstrip("\n").split("\n"):
        if line.startswith(("--- ", "+++ ")):
            continue
        match = HUNK_RE.match(line)
        if match:
            if current is not None:
                hunks.append(current)
            old_start = int(match.group(1))
            old_len = int(match.group(2) or 1)
            new_start = int(match.group(3))
            new_len = int(match.group(4) or 1)
            current = Hunk(old_start, old_len, new_start, new_len)
            continue
        if current is None:
            if line.strip():
                raise PatchError("patch must start with a @@ hunk header")
            continue
        if line.startswith("\\"):
            continue
        if not line:
            # A completely empty line inside a hunk is an empty context line.
            current.lines.append(" ")
            continue
        if line[0] not in " +-":
            raise PatchError(f"invalid hunk line: {line[:40]!r}")
        current.lines.append(line)
    if current is not None:
        hunks.append(current)
    if not hunks:
        raise PatchError("patch contains no hunks")
    return hunks


def apply_patch(original: str, patch: str) -> str:
    """Apply ``patch`` to ``original`` and return the new text."""
    hunks = parse_patch(patch)
    old_lines = original.splitlines()
    trailing_newline = original.endswith(("\n", "\r"))
    out: List[str] = []
    pos = 0

    for hunk in hunks:
        expected = [line[1:] for line in hunk.lines if not line.startswith("+")]
        start = max(0, hunk.old_start - 1)

        match_at = _find_window(old_lines, expected, pos, start)
        if match_at is None:
            raise PatchError(
                _mismatch_message(expected, old_lines, pos, hunk.old_start)
            )

        out.extend(old_lines[pos:match_at])
        for line in hunk.lines:
            if line.startswith(" "):
                out.append(line[1:])
            elif line.startswith("+"):
                out.append(line[1:])
            # '-' lines are dropped
        pos = match_at + len(expected)

    out.extend(old_lines[pos:])
    text = "\n".join(out)
    if trailing_newline or not old_lines:
        text += "\n"
    return text


def _norm(line: str) -> str:
    return line.rstrip("\r\n")


def _find_window(old: List[str], expected: List[str], pos: int, start: int) -> int | None:
    if not expected:
        return min(start, len(old))
    start = min(max(start, pos), max(0, len(old) - len(expected)))
    order = [start]
    order.extend(range(pos, len(old) - len(expected) + 1))
    seen = set()
    for idx in order:
        if idx in seen or idx < pos:
            continue
        seen.add(idx)
        window = [_norm(x) for x in old[idx: idx + len(expected)]]
        if window == expected:
            return idx
    return None


def _mismatch_message(expected: List[str], old: List[str], pos: int, old_start: int) -> str:
    first = expected[0] if expected else ""
    for idx in range(max(0, old_start - 3), min(len(old), old_start + 3)):
        if _norm(old[idx]) == first:
            return (
                f"patch context mismatch near line {old_start}; "
                f"the file changed. Re-read the file and retry with fresh context."
            )
    return (
        f"patch context not found (hunk starts at line {old_start}); "
        f"the file has {len(old)} lines. Re-read the file and retry."
    )
