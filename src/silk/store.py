"""SQLite persistence for tasks, messages, events, and key-value notes."""
from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(str(self.path), timeout=10)

    def _initialize(self) -> None:
        with self._connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    iterations INTEGER NOT NULL DEFAULT 0,
                    pending_tool TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id),
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL REFERENCES tasks(id),
                    kind TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS notes (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
            """)

    def create_task(self, goal: str) -> str:
        task_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute("INSERT INTO tasks (id, goal, status) VALUES (?, ?, 'queued')", (task_id, goal))
            db.execute("INSERT INTO messages (task_id, role, content) VALUES (?, 'user', ?)", (task_id, goal))
        return task_id

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT id, goal, status, iterations, pending_tool, created_at, updated_at FROM tasks WHERE id=?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        keys = ["id", "goal", "status", "iterations", "pending_tool", "created_at", "updated_at"]
        item = dict(zip(keys, row))
        item["pending_tool"] = json.loads(item["pending_tool"]) if item["pending_tool"] else None
        return item

    def set_status(self, task_id: str, status: str, *, pending_tool: dict[str, Any] | None = None, increment_iterations: bool = False) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE tasks SET status=?, pending_tool=?, iterations=iterations+?, updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (status, json.dumps(pending_tool) if pending_tool is not None else None, int(increment_iterations), task_id),
            )

    def add_message(self, task_id: str, role: str, content: str) -> None:
        if role not in {"system", "user", "assistant"}:
            raise ValueError("Unsupported message role.")
        with self._connect() as db:
            db.execute("INSERT INTO messages (task_id, role, content) VALUES (?, ?, ?)", (task_id, role, content))

    def get_messages(self, task_id: str) -> list[dict[str, str]]:
        with self._connect() as db:
            rows = db.execute("SELECT role, content FROM messages WHERE task_id=? ORDER BY id", (task_id,)).fetchall()
        return [{"role": role, "content": content} for role, content in rows]

    def add_event(self, task_id: str, kind: str, payload: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute("INSERT INTO events (task_id, kind, payload) VALUES (?, ?, ?)", (task_id, kind, json.dumps(payload, ensure_ascii=False)))

    def write_note(self, key: str, value: str) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT INTO notes (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP",
                (key, value),
            )

    def read_note(self, key: str) -> str | None:
        with self._connect() as db:
            row = db.execute("SELECT value FROM notes WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def list_notes(self) -> dict[str, str]:
        with self._connect() as db:
            rows = db.execute("SELECT key, value FROM notes ORDER BY key").fetchall()
        return dict(rows)
