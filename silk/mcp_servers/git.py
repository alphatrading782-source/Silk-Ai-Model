#!/usr/bin/env python3
"""
MCP Server: Git Operations
Provides git repository operations within a workspace.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


class GitServer:
    def __init__(self, workspace_root: str):
        self.workspace_root = Path(workspace_root).resolve()

    def _run(self, args: List[str]) -> Dict[str, Any]:
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip(),
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Command timed out"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def status(self) -> Dict[str, Any]:
        return self._run(["status", "--porcelain"])

    def diff(self, staged: bool = False) -> Dict[str, Any]:
        args = ["diff"]
        if staged:
            args.append("--staged")
        return self._run(args)

    def log(self, oneline: bool = True, count: int = 20) -> Dict[str, Any]:
        args = ["log"]
        if oneline:
            args.append("--oneline")
        args.extend(["-n", str(count)])
        return self._run(args)

    def add(self, paths: List[str]) -> Dict[str, Any]:
        return self._run(["add", *paths])

    def commit(self, message: str) -> Dict[str, Any]:
        return self._run(["commit", "-m", message])

    def push(self, remote: str = "origin", branch: str = "") -> Dict[str, Any]:
        args = ["push", remote]
        if branch:
            args.append(branch)
        return self._run(args)

    def pull(self, remote: str = "origin", branch: str = "") -> Dict[str, Any]:
        args = ["pull", remote]
        if branch:
            args.append(branch)
        return self._run(args)

    def branch(self, list_all: bool = False) -> Dict[str, Any]:
        args = ["branch"]
        if list_all:
            args.append("-a")
        return self._run(args)

    def checkout(self, target: str, create: bool = False) -> Dict[str, Any]:
        args = ["checkout"]
        if create:
            args.append("-b")
        args.append(target)
        return self._run(args)

    def merge(self, branch: str) -> Dict[str, Any]:
        return self._run(["merge", branch])

    def reset(self, mode: str = "mixed", target: str = "HEAD") -> Dict[str, Any]:
        return self._run(["reset", f"--{mode}", target])

    def stash(self, action: str = "push", message: str = "") -> Dict[str, Any]:
        args = ["stash", action]
        if message:
            args.extend(["-m", message])
        return self._run(args)

    def init(self) -> Dict[str, Any]:
        return self._run(["init"])


def main():
    workspace = os.environ.get("MCP_GIT_ROOT", ".")
    server = GitServer(workspace)

    tools = {
        "status": {"description": "Show working tree status", "inputSchema": {"type": "object", "properties": {}}},
        "diff": {"description": "Show changes", "inputSchema": {"type": "object", "properties": {"staged": {"type": "boolean", "default": False}}}},
        "log": {"description": "Show commit history", "inputSchema": {"type": "object", "properties": {"oneline": {"type": "boolean", "default": True}, "count": {"type": "integer", "default": 20}}}},
        "add": {"description": "Stage files", "inputSchema": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}, "required": ["paths"]}},
        "commit": {"description": "Create commit", "inputSchema": {"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}},
        "push": {"description": "Push to remote", "inputSchema": {"type": "object", "properties": {"remote": {"type": "string", "default": "origin"}, "branch": {"type": "string", "default": ""}}}},
        "pull": {"description": "Pull from remote", "inputSchema": {"type": "object", "properties": {"remote": {"type": "string", "default": "origin"}, "branch": {"type": "string", "default": ""}}}},
        "branch": {"description": "List branches", "inputSchema": {"type": "object", "properties": {"list_all": {"type": "boolean", "default": False}}}},
        "checkout": {"description": "Switch branch", "inputSchema": {"type": "object", "properties": {"target": {"type": "string"}, "create": {"type": "boolean", "default": False}}, "required": ["target"]}},
        "merge": {"description": "Merge branch", "inputSchema": {"type": "object", "properties": {"branch": {"type": "string"}}, "required": ["branch"]}},
        "reset": {"description": "Reset HEAD", "inputSchema": {"type": "object", "properties": {"mode": {"type": "string", "default": "mixed"}, "target": {"type": "string", "default": "HEAD"}}}},
        "stash": {"description": "Stash changes", "inputSchema": {"type": "object", "properties": {"action": {"type": "string", "default": "push"}, "message": {"type": "string", "default": ""}}}},
        "init": {"description": "Initialize git repo", "inputSchema": {"type": "object", "properties": {}}},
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
                    "serverInfo": {"name": "git", "version": "1.0.0"},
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