"""Built-in workspace and memory tools for SILK."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from silk.memory import MemoryStore
from silk.providers import ToolSpec


class BuiltinToolkit:
    """Provides safe, workspace-scoped file tools and long-term memory tools."""

    def __init__(self, memory: MemoryStore, workspace_root: Path) -> None:
        self.memory = memory
        self.workspace_root = workspace_root.resolve()

    def _resolve_safe(self, rel_path: str) -> Path:
        target = (self.workspace_root / rel_path).resolve()
        if target != self.workspace_root and self.workspace_root not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name="save_memory",
                description="Save an important fact, preference, or finding to long-term memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Fact or note to remember."},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["content"],
                },
            ),
            ToolSpec(
                name="recall_memory",
                description="Search long-term memory for relevant past facts or notes.",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            ToolSpec(
                name="list_files",
                description="List files in a directory inside the SILK workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Relative directory path (default '.')."}},
                },
            ),
            ToolSpec(
                name="read_file",
                description="Read a UTF-8 text file inside the SILK workspace.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "Relative file path."}},
                    "required": ["path"],
                },
            ),
            ToolSpec(
                name="write_file",
                description="Write or overwrite a UTF-8 text file inside the SILK workspace.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path."},
                        "content": {"type": "string", "description": "Text content to write."},
                    },
                    "required": ["path", "content"],
                },
            ),
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> str | None:
        """Execute a built-in tool, or return None if the name is not a built-in tool."""
        if name == "save_memory":
            mem_id = self.memory.add_memory(
                content=str(arguments.get("content", "")),
                tags=[str(t) for t in arguments.get("tags", [])],
            )
            return json.dumps({"saved": True, "memory_id": mem_id})

        if name == "recall_memory":
            records = self.memory.search_memories(str(arguments.get("query", "")))
            return json.dumps([{"id": r.id, "content": r.content, "tags": r.tags} for r in records])

        if name == "list_files":
            rel = str(arguments.get("path", "."))
            target = self._resolve_safe(rel)
            if not target.is_dir():
                return json.dumps({"error": f"Not a directory: {rel}"})
            entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return json.dumps({"path": rel, "entries": entries[:200]})

        if name == "read_file":
            rel = str(arguments.get("path", ""))
            target = self._resolve_safe(rel)
            if not target.is_file():
                return json.dumps({"error": f"File not found: {rel}"})
            return target.read_text(encoding="utf-8")[:16000]

        if name == "write_file":
            rel = str(arguments.get("path", ""))
            target = self._resolve_safe(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            content = str(arguments.get("content", ""))
            target.write_text(content, encoding="utf-8")
            return json.dumps({"written": True, "path": rel, "bytes": len(content.encode("utf-8"))})

        return None
