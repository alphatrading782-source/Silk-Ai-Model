"""Lightweight stdio MCP (Model Context Protocol) client for SILK."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from silk.providers import ToolSpec


@dataclass(slots=True)
class MCPServerConfig:
    """Configuration for a single stdio MCP server."""

    name: str
    command: str
    args: list[str]
    env: dict[str, str] | None = None


class MCPStdioClient:
    """JSON-RPC 2.0 client communicating with an MCP server over stdin/stdout."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self.tools: list[ToolSpec] = []

    def start(self) -> None:
        """Spawn the MCP server process and complete the MCP initialize handshake."""
        env = os.environ.copy()
        if self.config.env:
            env.update(self.config.env)

        self._proc = subprocess.Popen(
            [self.config.command, *self.config.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "silk-agent", "version": "0.1.0"},
            },
        )
        self._notify("notifications/initialized", {})
        self.refresh_tools()

    def refresh_tools(self) -> list[ToolSpec]:
        """Discover available tools from the MCP server."""
        result = self._request("tools/list", {})
        specs: list[ToolSpec] = []
        for item in result.get("tools", []):
            specs.append(
                ToolSpec(
                    name=f"{self.config.name}__{item['name']}",
                    description=item.get("description", ""),
                    parameters=item.get("inputSchema") or {"type": "object", "properties": {}},
                )
            )
        self.tools = specs
        return specs

    def call_tool(self, raw_tool_name: str, arguments: dict[str, Any]) -> str:
        """Invoke a tool on the MCP server and return its text output."""
        result = self._request("tools/call", {"name": raw_tool_name, "arguments": arguments})
        parts = []
        for block in result.get("content", []):
            if block.get("type") == "text":
                parts.append(block.get("text", ""))
            else:
                parts.append(json.dumps(block))
        return "\n".join(parts) if parts else json.dumps(result)

    def close(self) -> None:
        """Terminate the MCP server subprocess and close stdio pipes."""
        if self._proc is None:
            return
        try:
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    pipe.close()
            self._proc.terminate()
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()
        finally:
            self._proc = None

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("MCP server is not started")
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP server is not started")

        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MCP server '{self.config.name}' closed stdout. {stderr}".strip())
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if payload.get("id") != req_id:
                continue
            if "error" in payload:
                raise RuntimeError(f"MCP error from '{self.config.name}': {payload['error']}")
            return payload.get("result") or {}


class MCPManager:
    """Manages multiple MCP servers loaded from mcp_servers.json."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self.clients: dict[str, MCPStdioClient] = {}

    def start_all(self) -> list[str]:
        """Load mcp_servers.json and start all configured servers. Returns any warnings."""
        warnings: list[str] = []
        if not self.config_path.is_file():
            return warnings

        data = json.loads(self.config_path.read_text(encoding="utf-8"))
        servers = data.get("mcpServers", {})
        for name, cfg in servers.items():
            client = MCPStdioClient(
                MCPServerConfig(
                    name=name,
                    command=cfg["command"],
                    args=list(cfg.get("args", [])),
                    env=cfg.get("env"),
                )
            )
            try:
                client.start()
                self.clients[name] = client
            except Exception as exc:
                warnings.append(f"Failed to start MCP server '{name}': {exc}")
        return warnings

    def all_tools(self) -> list[ToolSpec]:
        """Return all discovered tools across connected MCP servers."""
        specs: list[ToolSpec] = []
        for client in self.clients.values():
            specs.extend(client.tools)
        return specs

    def call_tool(self, namespaced_name: str, arguments: dict[str, Any]) -> str:
        """Route a namespaced tool call (<server>__<tool>) to the owning MCP client."""
        if "__" not in namespaced_name:
            raise ValueError(f"Invalid MCP tool name: {namespaced_name}")
        server_name, raw_name = namespaced_name.split("__", 1)
        client = self.clients.get(server_name)
        if client is None:
            raise ValueError(f"Unknown MCP server: {server_name}")
        return client.call_tool(raw_name, arguments)

    def close_all(self) -> None:
        """Shut down all running MCP servers."""
        for client in self.clients.values():
            client.close()
        self.clients.clear()
