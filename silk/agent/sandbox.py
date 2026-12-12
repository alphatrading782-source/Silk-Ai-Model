"""Path confinement and command allowlisting for the agent.

Rules:
- every path is resolved inside the repository root (symlink-safe);
- commands are argument lists, never a shell string;
- only allowlisted executables and git subcommands run;
- output is capped and a timeout always applies.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

SHELL_META = set("|&;<>`$%\n\r")
PROTECTED_DIRS = {".git", ".silk", ".venv", "venv", "node_modules", "__pycache__"}

ALLOWED_EXES = {
    "python", "python3", "py", "pytest",
    "git", "ls", "dir", "type", "cat", "findstr", "where",
}
GIT_SUBCOMMANDS = {"status", "diff", "log", "show", "ls-files", "rev-parse"}


class SandboxError(RuntimeError):
    """Raised when a path or command is outside the sandbox policy."""


@dataclass
class RunResult:
    ok: bool
    exit_code: int
    output: str
    command: str

    def as_text(self) -> str:
        head = f"exit={self.exit_code}"
        return f"{head}\n{self.output}".rstrip()


class Sandbox:
    def __init__(self, root: Path, *, timeout: int = 120, max_output: int = 4_000) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise SandboxError(f"repo root does not exist: {self.root}")
        self.timeout = timeout
        self.max_output = max_output

    # ── paths ────────────────────────────────────────────────────────
    def resolve(self, path: str, *, allow_protected: bool = False) -> Path:
        raw = Path(str(path or "."))
        if raw.is_absolute():
            raise SandboxError(f"absolute paths are not allowed: {path}")
        target = (self.root / raw).resolve()
        try:
            target.relative_to(self.root)
        except ValueError:
            raise SandboxError(f"path escapes the repository: {path}") from None
        if not allow_protected:
            parts = {p.lower() for p in target.relative_to(self.root).parts}
            blocked = parts & {p.lower() for p in PROTECTED_DIRS}
            if blocked:
                raise SandboxError(f"path is protected: {sorted(blocked)[0]}")
        return target

    def rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def read_text(self, path: str, *, max_bytes: int = 2_000_000) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise SandboxError(f"not a file: {path}")
        if target.stat().st_size > max_bytes:
            raise SandboxError(f"file too large to read ({target.stat().st_size} bytes)")
        try:
            return target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise SandboxError(f"cannot read {path}: {exc}") from exc

    def write_text(self, path: str, text: str, *, backup: bool = True) -> Path:
        target = self.resolve(path)
        if target.is_dir():
            raise SandboxError(f"is a directory: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if backup and target.is_file():
            archive = self.root / ".silk" / "patches"
            archive.mkdir(parents=True, exist_ok=True)
            stamp = __import__("time").strftime("%Y%m%d-%H%M%S")
            (archive / f"{target.name}.{stamp}.orig").write_text(
                target.read_text(encoding="utf-8", errors="replace"), encoding="utf-8"
            )
        target.write_text(text, encoding="utf-8", newline="")
        return target

    # ── commands ─────────────────────────────────────────────────────
    def run(self, command: object) -> RunResult:
        argv = self._argv(command)
        exe = Path(argv[0]).name.lower()
        if exe.endswith(".exe"):
            exe = exe[:-4]
        if exe not in ALLOWED_EXES:
            raise SandboxError(
                f"command not allowed: {argv[0]!r}. Allowed: {', '.join(sorted(ALLOWED_EXES))}"
            )
        if exe == "git":
            sub = next((a for a in argv[1:] if not a.startswith("-")), "")
            if sub not in GIT_SUBCOMMANDS:
                raise SandboxError(
                    f"git {sub!r} is not allowed (read-only: {', '.join(sorted(GIT_SUBCOMMANDS))})"
                )
        if exe in {"python", "python3", "py"}:
            argv[0] = sys.executable
        elif exe == "pytest":
            argv = [sys.executable, "-m", "pytest", *argv[1:]]

        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, 124, f"timed out after {self.timeout}s", " ".join(argv))
        except OSError as exc:
            return RunResult(False, 127, f"cannot run: {exc}", " ".join(argv))

        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > self.max_output:
            out = out[: self.max_output] + f"\n... [truncated, {len(out)} chars total]"
        return RunResult(proc.returncode == 0, proc.returncode, out.strip(), " ".join(argv))

    def _argv(self, command: object) -> List[str]:
        if isinstance(command, str):
            if any(ch in command for ch in SHELL_META):
                raise SandboxError("shell operators are not allowed in run commands")
            argv = shlex.split(command, posix=(os.name != "nt"))
        else:
            argv = [str(a) for a in command]  # type: ignore[arg-type]
        if not argv:
            raise SandboxError("empty command")
        for token in argv:
            if any(ch in token for ch in SHELL_META):
                raise SandboxError(f"shell operator found in argument: {token!r}")
        return argv
