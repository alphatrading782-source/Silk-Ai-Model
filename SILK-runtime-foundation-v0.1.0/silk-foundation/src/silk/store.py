"""SQLite persistence for tasks, conversation turns, events, and notes."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    iterations INTEGER NOT NULL DEFAULT 0,
                    pending_tool_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_task ON messages(task_id, id);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
                    event_type TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS notes (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def create_task(self, goal: str) -> str:
        task_id = str(uuid.uuid4())
        now = utc_now()
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO tasks(id, goal, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (task_id, goal, "pending", now, now),
            )
            connection.execute(
                "INSERT INTO messages(task_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (task_id, "user", goal, now),
            )
            connection.execute(
                "INSERT INTO events(task_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (task_id, "task_created", json.dumps({"goal": goal}), now),
            )
        return task_id

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["pending_tool"] = (
            json.loads(result["pending_tool_json"]) if result["pending_tool_json"] else None
        )
        return result

    def add_message(self, task_id: str, role: str, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO messages(task_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (task_id, role, content, utc_now()),
            )

    def get_messages(self, task_id: str) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT role, content FROM messages WHERE task_id = ? ORDER BY id", (task_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def set_status(
        self,
        task_id: str,
        status: str,
        *,
        pending_tool: dict[str, Any] | None = None,
        increment_iterations: bool = False,
    ) -> None:
        pending_json = json.dumps(pending_tool) if pending_tool is not None else None
        with self._connect() as connection:
            connection.execute(
                """UPDATE tasks
                   SET status = ?, pending_tool_json = ?, updated_at = ?,
                       iterations = iterations + ?
                   WHERE id = ?""",
                (status, pending_json, utc_now(), int(increment_iterations), task_id),
            )

    def add_event(self, task_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO events(task_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (task_id, event_type, json.dumps(payload, ensure_ascii=False), utc_now()),
            )

    def get_events(self, task_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT event_type, payload_json, created_at FROM events WHERE task_id = ? ORDER BY id",
                (task_id,),
            ).fetchall()
        return [
            {"event_type": row["event_type"], "payload": json.loads(row["payload_json"]), "created_at": row["created_at"]}
            for row in rows
        ]

    def list_notes(self) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute("SELECT key, value, updated_at FROM notes ORDER BY key").fetchall()
        return [dict(row) for row in rows]

    def read_note(self, key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM notes WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def write_note(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO notes(key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, value, utc_now()),
            )
