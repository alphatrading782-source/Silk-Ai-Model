#!/usr/bin/env python3
"""
MCP Server: Filesystem Operations
Provides secure file operations within a workspace root.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


class FilesystemServer:
    def __init__(self, workspace_root: str):
        self.workspace_root = Path(workspace_root).resolve()
        self.workspace_root.mkdir(parents=True, exist_ok=True)

    def _resolve_safe(self, rel_path: str) -> Path:
        target = (self.workspace_root / rel_path).resolve()
        if target != self.workspace_root and self.workspace_root not in target.parents:
            raise ValueError(f"Path escapes workspace: {rel_path}")
        return target

    def list_files(self, path: str = ".") -> Dict[str, Any]:
        target = self._resolve_safe(path)
        if not target.is_dir():
            return {"error": f"Not a directory: {path}"}
        entries = []
        for p in sorted(target.iterdir()):
            entries.append({
                "name": p.name,
                "path": str(p.relative_to(self.workspace_root)),
                "type": "directory" if p.is_dir() else "file",
                "size": p.stat().st_size if p.is_file() else None,
            })
        return {"path": path, "entries": entries}

    def read_file(self, path: str) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        if not target.is_file():
            return {"error": f"File not found: {path}"}
        content = target.read_text(encoding="utf-8", errors="replace")
        return {"path": path, "content": content, "size": len(content)}

    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"written": True, "path": path, "bytes": len(content.encode("utf-8"))}

    def delete_file(self, path: str) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        if not target.exists():
            return {"error": f"Not found: {path}"}
        if target.is_dir():
            import shutil
            shutil.rmtree(target)
        else:
            target.unlink()
        return {"deleted": True, "path": path}

    def create_directory(self, path: str) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        target.mkdir(parents=True, exist_ok=True)
        return {"created": True, "path": path}

    def file_exists(self, path: str) -> Dict[str, Any]:
        target = self._resolve_safe(path)
        return {"exists": target.exists(), "is_file": target.is_file(), "is_dir": target.is_dir()}

    def glob(self, pattern: str) -> Dict[str, Any]:
        target = self._resolve_safe(".")
        matches = []
        for p in target.rglob(pattern):
            if p.is_file():
                matches.append(str(p.relative_to(self.workspace_root)))
        return {"pattern": pattern, "matches": matches}


def main():
    workspace = os.environ.get("MCP_FILESYSTEM_ROOT", ".")
    server = FilesystemServer(workspace)

    tools = {
        "list_files": {
            "description": "List files in a directory",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string", "default": "."}}},
        },
        "read_file": {
            "description": "Read a file",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
        "write_file": {
            "description": "Write a file",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
        },
        "delete_file": {
            "description": "Delete a file or directory",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
        "create_directory": {
            "description": "Create a directory",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
        "file_exists": {
            "description": "Check if path exists",
            "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
        "glob": {
            "description": "Find files matching pattern",
            "inputSchema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]},
        },
    }

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = req.get("method")
        req_id = req.get("id")

        if method == "initialize":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "filesystem", "version": "1.0.0"},
                },
            }
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [
                {"name": name, **spec} for name, spec in tools.items()
            ]}}
        elif method == "tools/call":
            name = req["params"]["name"]
            args = req["params"].get("arguments", {})
            try:
                method_func = getattr(server, name)
                result = method_func(**args)
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(result)}]}}
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        print(json.dumps(resp), flush=True)


if __name__ == "__main__":
    main()