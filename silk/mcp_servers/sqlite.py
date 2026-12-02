#!/usr/bin/env python3
"""
MCP Server: SQLite Database Operations
Execute SQL queries on SQLite databases.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List


class SqliteServer:
    def __init__(self, workspace_root: str, db_name: str = "data.db"):
        self.workspace_root = Path(workspace_root).resolve()
        self.db_path = self.workspace_root / db_name

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def query(self, sql: str, params: List[Any] = None) -> Dict[str, Any]:
        try:
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(sql, params or [])
                if sql.strip().upper().startswith("SELECT"):
                    rows = [dict(row) for row in cur.fetchall()]
                    return {"success": True, "rows": rows, "rowcount": len(rows)}
                else:
                    conn.commit()
                    return {"success": True, "rowcount": cur.rowcount, "lastrowid": cur.lastrowid}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def execute_many(self, sql: str, params_list: List[List[Any]]) -> Dict[str, Any]:
        try:
            with self._connect() as conn:
                cur = conn.executemany(sql, params_list)
                conn.commit()
                return {"success": True, "rowcount": cur.rowcount}
        except Exception as exc:
            return {"success": False, "error": str(exc)}

    def tables(self) -> Dict[str, Any]:
        return self.query("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")

    def schema(self, table: str) -> Dict[str, Any]:
        return self.query(f"PRAGMA table_info({table})")

    def indexes(self, table: str) -> Dict[str, Any]:
        return self.query(f"PRAGMA index_list({table})")


def main():
    workspace = os.environ.get("MCP_SQLITE_ROOT", ".")
    db_name = os.environ.get("MCP_SQLITE_DB", "data.db")
    server = SqliteServer(workspace, db_name)

    tools = {
        "query": {
            "description": "Execute SELECT query",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                    "params": {"type": "array", "items": {}},
                },
                "required": ["sql"],
            },
        },
        "execute": {
            "description": "Execute INSERT/UPDATE/DELETE",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                    "params": {"type": "array", "items": {}},
                },
                "required": ["sql"],
            },
        },
        "execute_many": {
            "description": "Execute multiple parameter sets",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "sql": {"type": "string"},
                    "params_list": {"type": "array", "items": {"type": "array", "items": {}}},
                },
                "required": ["sql", "params_list"],
            },
        },
        "tables": {"description": "List all tables", "inputSchema": {"type": "object", "properties": {}}},
        "schema": {"description": "Show table schema", "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}},
        "indexes": {"description": "Show table indexes", "inputSchema": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}},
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
                    "serverInfo": {"name": "sqlite", "version": "1.0.0"},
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