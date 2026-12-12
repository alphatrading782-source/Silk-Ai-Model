"""A compact Python repo map built with ``ast`` — no embeddings required.

The map is what makes a 2k-token context feel bigger: the model can ask
"where is X?" instead of reading ten files.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SKIP_DIRS = {
    ".git", ".silk", ".venv", "venv", "env", "node_modules", "__pycache__",
    "data", "checkpoints", "dist", "build", ".mypy_cache", ".pytest_cache",
    "silk_data", "kaggle_out_silkai", "silk_data_medium",
}


@dataclass
class Symbol:
    name: str
    kind: str
    line: int
    end_line: int
    signature: str = ""


@dataclass
class FileInfo:
    path: str
    symbols: List[Symbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    lines: int = 0


class RepoIndex:
    def __init__(self, root: Path, files: Dict[str, FileInfo]) -> None:
        self.root = root
        self.files = files

    @classmethod
    def build(cls, root: Path, *, max_files: int = 600) -> "RepoIndex":
        root = Path(root).resolve()
        files: Dict[str, FileInfo] = {}
        for path in _walk_python(root, max_files):
            rel = path.relative_to(root).as_posix()
            try:
                source = path.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(source)
            except (OSError, SyntaxError):
                files[rel] = FileInfo(rel)
                continue
            info = FileInfo(rel, lines=source.count("\n") + 1)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for alias in node.names:
                        info.imports.append(alias.name.split(".")[0])
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    info.symbols.append(
                        Symbol(
                            node.name,
                            "async def" if isinstance(node, ast.AsyncFunctionDef) else "def",
                            node.lineno,
                            getattr(node, "end_lineno", node.lineno),
                            _signature(node),
                        )
                    )
                elif isinstance(node, ast.ClassDef):
                    info.symbols.append(
                        Symbol(
                            node.name,
                            "class",
                            node.lineno,
                            getattr(node, "end_lineno", node.lineno),
                            _class_signature(node),
                        )
                    )
            info.symbols.sort(key=lambda s: s.line)
            info.imports = sorted(set(info.imports))
            files[rel] = info
        return cls(root, files)

    def map_text(self, max_chars: int = 6_000) -> str:
        lines: List[str] = []
        for rel in sorted(self.files):
            info = self.files[rel]
            if not info.symbols:
                continue
            parts = []
            for sym in info.symbols[:12]:
                parts.append(f"{sym.signature} [{sym.line}-{sym.end_line}]")
            line = f"{rel}: " + "; ".join(parts)
            lines.append(line)
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 40].rsplit("\n", 1)[0] + "\n... [map truncated]"
        return text

    def find(self, name: str) -> List[Tuple[str, Symbol]]:
        hits = []
        for rel, info in sorted(self.files.items()):
            for sym in info.symbols:
                if sym.name == name or sym.name.lower() == name.lower():
                    hits.append((rel, sym))
        return hits

    def outline(self, rel_path: str) -> str:
        info = self.files.get(rel_path.replace("\\", "/"))
        if info is None:
            return ""
        lines = [f"{info.path} ({info.lines} lines)"]
        if info.imports:
            lines.append("imports: " + ", ".join(info.imports[:20]))
        for sym in info.symbols:
            lines.append(f"  {sym.line:4d}-{sym.end_line:<4d} {sym.kind} {sym.signature}")
        return "\n".join(lines)


def _walk_python(root: Path, max_files: int) -> Iterable[Path]:
    count = 0
    for path in sorted(root.rglob("*.py")):
        if any(part.lower() in SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        yield path
        count += 1
        if count >= max_files:
            return


def _signature(node: ast.AST) -> str:
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = "..."
    if len(args) > 70:
        args = args[:67] + "..."
    name = node.name
    return f"{name}({args})"


def _class_signature(node: ast.ClassDef) -> str:
    bases = []
    for base in node.bases:
        try:
            bases.append(ast.unparse(base))
        except Exception:
            continue
    return node.name + (f"({', '.join(bases)})" if bases else "")
