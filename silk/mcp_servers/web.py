#!/usr/bin/env python3
"""
MCP Server: Web HTTP Requests
Make HTTP requests to web APIs.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional


class WebServer:
    def __init__(self, allowed_domains: Optional[List[str]] = None, timeout: int = 30):
        self.allowed_domains = allowed_domains
        self.timeout = timeout

    def _is_allowed(self, url: str) -> bool:
        if not self.allowed_domains:
            return True
        from urllib.parse import urlparse
        try:
            domain = urlparse(url).netloc
            return any(domain == d or domain.endswith("." + d) for d in self.allowed_domains)
        except Exception:
            return False

    def request(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        data: Optional[str] = None,
        json_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self._is_allowed(url):
            return {"success": False, "error": f"Domain not allowed: {url}"}

        req_headers = {"User-Agent": "SILK-MCP/1.0"}
        if headers:
            req_headers.update(headers)

        body = None
        if json_data is not None:
            body = json.dumps(json_data).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        elif data is not None:
            body = data.encode("utf-8")

        req = urllib.request.Request(url, data=body, headers=req_headers, method=method)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                content = resp.read().decode("utf-8", errors="replace")
                return {
                    "success": True,
                    "status": resp.status,
                    "headers": dict(resp.headers),
                    "content": content,
                }
        except urllib.error.HTTPError as exc:
            return {"success": False, "status": exc.code, "error": exc.read().decode("utf-8", errors="replace")}
        except urllib.error.URLError as exc:
            return {"success": False, "error": str(exc.reason)}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def get(self, url: str, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return self.request(url, "GET", headers)

    def post(self, url: str, data: Optional[str] = None, json_data: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return self.request(url, "POST", headers, data, json_data)

    def put(self, url: str, data: Optional[str] = None, json_data: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return self.request(url, "PUT", headers, data, json_data)

    def delete(self, url: str, headers: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return self.request(url, "DELETE", headers)


def main():
    allowed = os.environ.get("MCP_WEB_ALLOWED", "").split(",") if os.environ.get("MCP_WEB_ALLOWED") else None
    timeout = int(os.environ.get("MCP_WEB_TIMEOUT", "30"))
    server = WebServer(allowed, timeout)

    tools = {
        "get": {
            "description": "HTTP GET request",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["url"],
            },
        },
        "post": {
            "description": "HTTP POST request",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "data": {"type": "string"},
                    "json": {"type": "object"},
                    "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["url"],
            },
        },
        "put": {
            "description": "HTTP PUT request",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "data": {"type": "string"},
                    "json": {"type": "object"},
                    "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["url"],
            },
        },
        "delete": {
            "description": "HTTP DELETE request",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["url"],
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
                    "serverInfo": {"name": "web", "version": "1.0.0"},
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