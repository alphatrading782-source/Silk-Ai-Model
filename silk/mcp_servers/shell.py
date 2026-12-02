#!/usr/bin/env python3
"""
MCP Server: Shell Command Execution
Execute shell commands securely within workspace.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


class ShellServer:
    def __init__(self, workspace_root: str, allowed_commands: Optional[List[str]] = None):
        self.workspace_root = Path(workspace_root).resolve()
        self.allowed_commands = allowed_commands or [
            "python", "python3", "pip", "pytest", "black", "ruff", "mypy",
            "git", "ls", "cat", "head", "tail", "grep", "find", "wc",
            "echo", "mkdir", "rm", "cp", "mv", "chmod", "touch",
        ]

    def _is_allowed(self, command: str) -> bool:
        parts = shlex.split(command)
        if not parts:
            return False
        base = os.path.basename(parts[0])
        return base in self.allowed_commands or parts[0] in self.allowed_commands

    def execute(self, command: str, timeout: int = 60) -> Dict[str, Any]:
        if not self._is_allowed(command):
            return {"success": False, "error": f"Command not allowed: {command}"}

        try:
            result = subprocess.run(
                command,
                cwd=self.workspace_root,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode,
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Command timed out after {timeout}s"}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def execute_python(self, code: str, timeout: int = 60) -> Dict[str, Any]:
        """Execute Python code snippet."""
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            f.flush()
            try:
                result = subprocess.run(
                    [sys.executable, f.name],
                    cwd=self.workspace_root,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                return {
                    "success": result.returncode == 0,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                    "returncode": result.returncode,
                }
            except subprocess.TimeoutExpired:
                return {"success": False, "error": f"Execution timed out after {timeout}s"}
            except Exception as exc:
                return {"success": False, "error": str(exc)}
            finally:
                os.unlink(f.name)


def main():
    workspace = os.environ.get("MCP_SHELL_ROOT", ".")
    allowed = os.environ.get("MCP_SHELL_ALLOWED", "").split(",") if os.environ.get("MCP_SHELL_ALLOWED") else None
    server = ShellServer(workspace, allowed)

    tools = {
        "execute": {
            "description": "Execute a shell command",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer", "default": 60},
                },
                "required": ["command"],
            },
        },
        "execute_python": {
            "description": "Execute Python code snippet",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "integer", "default": 60},
                },
                "required": ["code"],
            },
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
                    "serverInfo": {"name": "shell", "version": "1.0.0"},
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