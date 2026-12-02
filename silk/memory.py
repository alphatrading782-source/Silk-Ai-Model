"""SQLite-backed long-term memory and persistent task store for SILK."""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class TaskRecord:
    """Represents a persistent long-term task."""

    id: int
    title: str
    goal: str
    status: str
    step_count: int
    checkpoints: list[dict[str, Any]]
    result: str | None
    created_at: str
    updated_at: str


@dataclass(slots=True)
class MemoryRecord:
    """Represents a stored long-term memory item."""

    id: int
    content: str
    tags: list[str]
    created_at: str


class MemoryStore:
    """Manages persistent tasks and long-term memories in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    step_count INTEGER NOT NULL DEFAULT 0,
                    checkpoints TEXT NOT NULL DEFAULT '[]',
                    result TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def add_memory(self, content: str, tags: list[str] | None = None) -> int:
        """Persist a long-term memory item and return its ID."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO memories (content, tags, created_at) VALUES (?, ?, ?)",
                (content, json.dumps(tags or []), now),
            )
            return int(cur.lastrowid)

    def search_memories(self, query: str, limit: int = 8) -> list[MemoryRecord]:
        """Search stored memories by keyword match, falling back to most recent."""
        terms = [t.strip().lower() for t in query.split() if len(t.strip()) >= 2]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, content, tags, created_at FROM memories ORDER BY id DESC LIMIT 100"
            ).fetchall()

        records = [
            MemoryRecord(
                id=row["id"],
                content=row["content"],
                tags=json.loads(row["tags"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]
        if not terms:
            return records[:limit]

        scored: list[tuple[int, MemoryRecord]] = []
        for rec in records:
            haystack = f"{rec.content} {' '.join(rec.tags)}".lower()
            score = sum(1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda item: (item[0], item[1].id), reverse=True)
        return [rec for _, rec in scored[:limit]]

    def create_task(self, title: str, goal: str) -> TaskRecord:
        """Create a new persistent long-term task."""
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tasks (title, goal, status, step_count, checkpoints, created_at, updated_at)
                VALUES (?, ?, 'pending', 0, '[]', ?, ?)
                """,
                (title, goal, now, now),
            )
            task_id = int(cur.lastrowid)
        task = self.get_task(task_id)
        assert task is not None
        return task

    def get_task(self, task_id: int) -> TaskRecord | None:
        """Fetch a task by ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def list_tasks(self, status: str | None = None) -> list[TaskRecord]:
        """List all tasks, optionally filtered by status."""
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
        return [self._row_to_task(r) for r in rows]

    def append_checkpoint(
        self,
        task_id: int,
        note: str,
        status: str = "in_progress",
        result: str | None = None,
    ) -> TaskRecord:
        """Append a checkpoint to a task and update its status."""
        task = self.get_task(task_id)
        if task is None:
            raise ValueError(f"Task {task_id} not found")

        checkpoints = list(task.checkpoints)
        checkpoints.append({"step": task.step_count + 1, "note": note, "at": _utc_now()})
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE tasks
                SET status = ?, step_count = ?, checkpoints = ?, result = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    task.step_count + 1,
                    json.dumps(checkpoints),
                    result if result is not None else task.result,
                    now,
                    task_id,
                ),
            )
        updated = self.get_task(task_id)
        assert updated is not None
        return updated

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            id=row["id"],
            title=row["title"],
            goal=row["goal"],
            status=row["status"],
            step_count=row["step_count"],
            checkpoints=json.loads(row["checkpoints"]),
            result=row["result"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
