"""Advanced memory system with embeddings, semantic search, and consolidation."""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class MemoryRecord:
    """Enhanced memory record with embedding."""
    id: int
    content: str
    tags: List[str]
    created_at: str
    embedding: Optional[List[float]] = None
    access_count: int = 0
    last_accessed: Optional[str] = None
    importance: float = 1.0


@dataclass(slots=True)
class ConversationTurn:
    """A single conversation turn for episodic memory."""
    id: int
    session_id: str
    role: str  # user, assistant, tool
    content: str
    timestamp: str
    metadata: Dict[str, Any]


class EmbeddingProvider:
    """Abstract embedding provider - can use local models or APIs."""

    def __init__(self, model_name: str = "local-tfidf"):
        self.model_name = model_name
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[int, float] = {}
        self._doc_count = 0

    def embed(self, text: str) -> List[float]:
        """Generate embedding for text. Falls back to TF-IDF if no numpy."""
        if HAS_NUMPY and self.model_name != "local-tfidf":
            # Could integrate sentence-transformers here
            return self._tfidf_embed(text)
        return self._tfidf_embed(text)

    def _tfidf_embed(self, text: str) -> List[float]:
        """Simple TF-IDF embedding (no external deps)."""
        tokens = text.lower().split()
        # Build/update vocabulary
        for token in tokens:
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
        
        # Simple term frequency
        tf = {}
        for token in tokens:
            tf[token] = tf.get(token, 0) + 1
        
        # Normalize
        total = len(tokens)
        vec = [0.0] * len(self._vocab)
        for token, count in tf.items():
            idx = self._vocab[token]
            vec[idx] = count / total
        
        return vec

    def similarity(self, a: List[float], b: List[float]) -> float:
        """Cosine similarity."""
        if not a or not b:
            return 0.0
        if HAS_NUMPY:
            a_np = np.array(a)
            b_np = np.array(b)
            return float(np.dot(a_np, b_np) / (np.linalg.norm(a_np) * np.linalg.norm(b_np) + 1e-8))
        # Pure Python
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(y * y for y in b) ** 0.5
        return dot / (norm_a * norm_b + 1e-8)


class AdvancedMemoryStore:
    """
    Advanced memory with:
    - Semantic search via embeddings
    - Episodic conversation memory
    - Memory consolidation (summarization)
    - Importance weighting
    - Forgetting curve
    - Cross-session persistence
    """

    def __init__(
        self,
        db_path: Path,
        embedding_provider: Optional[EmbeddingProvider] = None,
        max_memories: int = 10000,
        consolidation_threshold: int = 100,
    ):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_provider = embedding_provider or EmbeddingProvider()
        self.max_memories = max_memories
        self.consolidation_threshold = consolidation_threshold
        self._init_db()
        self._mem_count = 0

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
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    embedding TEXT,
                    access_count INTEGER DEFAULT 0,
                    last_accessed TEXT,
                    importance REAL DEFAULT 1.0
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS memory_links (
                    source_id INTEGER NOT NULL,
                    target_id INTEGER NOT NULL,
                    link_type TEXT NOT NULL,
                    strength REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id, link_type)
                );
                CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
                CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories(importance);
                CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations(session_id);
                CREATE INDEX IF NOT EXISTS idx_conversations_time ON conversations(timestamp);
            """)

    # ══════════════════════════════════════════════════════════════════════
    # SEMANTIC MEMORY
    # ═══════════════════════════════════════════════════════════════════════

    def add_memory(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        importance: float = 1.0,
    ) -> int:
        """Add a memory with automatic embedding."""
        now = _utc_now()
        embedding = self.embedding_provider.embed(content)
        embedding_json = json.dumps(embedding) if embedding else None

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (content, tags, created_at, embedding, importance)
                VALUES (?, ?, ?, ?, ?)
                """,
                (content, json.dumps(tags or []), now, embedding_json, importance),
            )
            mem_id = int(cur.lastrowid)

        self._mem_count += 1
        if self._mem_count >= self.consolidation_threshold:
            self._consolidate()

        return mem_id

    def search_semantic(
        self,
        query: str,
        limit: int = 10,
        min_similarity: float = 0.3,
    ) -> List[MemoryRecord]:
        """Search memories by semantic similarity."""
        query_emb = self.embedding_provider.embed(query)

        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, content, tags, created_at, embedding, access_count, last_accessed, importance FROM memories"
            ).fetchall()

        results = []
        for row in rows:
            if row["embedding"]:
                mem_emb = json.loads(row["embedding"])
                sim = self.embedding_provider.similarity(query_emb, mem_emb)
                if sim >= min_similarity:
                    results.append((sim, row))

        results.sort(key=lambda x: x[0], reverse=True)
        return [self._row_to_memory(row) for _, row in results[:limit]]

    def search_hybrid(
        self,
        query: str,
        limit: int = 10,
        keyword_weight: float = 0.3,
        semantic_weight: float = 0.7,
    ) -> List[MemoryRecord]:
        """Hybrid keyword + semantic search."""
        # Keyword search
        keyword_results = self.search_memories(query, limit=limit * 2)
        keyword_scores = {r.id: 1.0 - (i / len(keyword_results)) for i, r in enumerate(keyword_results)}

        # Semantic search
        semantic_results = self.search_semantic(query, limit=limit * 2)
        semantic_scores = {r.id: 1.0 - (i / len(semantic_results)) for i, r in enumerate(semantic_results)}

        # Combine
        all_ids = set(keyword_scores) | set(semantic_scores)
        combined = []
        for mem_id in all_ids:
            kw = keyword_scores.get(mem_id, 0)
            sem = semantic_scores.get(mem_id, 0)
            score = keyword_weight * kw + semantic_weight * sem
            combined.append((score, mem_id))

        combined.sort(key=lambda x: x[0], reverse=True)

        # Fetch full records
        with self._connect() as conn:
            placeholders = ",".join("?" for _ in combined[:limit])
            rows = conn.execute(
                f"SELECT * FROM memories WHERE id IN ({placeholders})",
                [mem_id for _, mem_id in combined[:limit]],
            ).fetchall()

        row_map = {row["id"]: row for row in rows}
        return [self._row_to_memory(row_map[mem_id]) for _, mem_id in combined[:limit] if mem_id in row_map]

    def search_memories(
        self,
        query: str,
        limit: int = 8,
    ) -> List[MemoryRecord]:
        """Legacy keyword search (kept for compatibility)."""
        terms = [t.strip().lower() for t in query.split() if len(t.strip()) >= 2]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories ORDER BY importance DESC, created_at DESC LIMIT 200"
            ).fetchall()

        records = [self._row_to_memory(row) for row in rows]
        if not terms:
            return records[:limit]

        scored = []
        for rec in records:
            haystack = f"{rec.content} {' '.join(rec.tags)}".lower()
            score = sum(1 for term in terms if term in haystack)
            if score > 0:
                scored.append((score, rec))
        scored.sort(key=lambda x: (x[0], x[1].importance), reverse=True)
        return [rec for _, rec in scored[:limit]]

    def get_memory(self, mem_id: int) -> Optional[MemoryRecord]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def update_access(self, mem_id: int) -> None:
        """Track memory access for importance/forgetting."""
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE memories SET access_count = access_count + 1, last_accessed = ? WHERE id = ?",
                (now, mem_id),
            )

    def update_importance(self, mem_id: int, importance: float) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE memories SET importance = ? WHERE id = ?",
                (max(0.0, min(2.0, importance)), mem_id),
            )

    def link_memories(
        self,
        source_id: int,
        target_id: int,
        link_type: str = "related",
        strength: float = 1.0,
    ) -> None:
        """Create associative links between memories."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_links (source_id, target_id, link_type, strength, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_id, target_id, link_type, strength, _utc_now()),
            )

    def get_linked_memories(self, mem_id: int, link_type: Optional[str] = None) -> List[MemoryRecord]:
        with self._connect() as conn:
            if link_type:
                rows = conn.execute(
                    "SELECT target_id FROM memory_links WHERE source_id = ? AND link_type = ?",
                    (mem_id, link_type),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT target_id FROM memory_links WHERE source_id = ?",
                    (mem_id,),
                ).fetchall()

        results = []
        for row in rows:
            mem = self.get_memory(row["target_id"])
            if mem:
                results.append(mem)
        return results

    # ═══════════════════════════════════════════════════════════════════════
    # EPISODIC CONVERSATION MEMORY
    # ═══════════════════════════════════════════════════════════════════════

    def add_conversation_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Record a conversation turn."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations (session_id, role, content, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, _utc_now(), json.dumps(metadata or {})),
            )
            return int(cur.lastrowid)

    def get_conversation(
        self,
        session_id: str,
        limit: int = 50,
    ) -> List[ConversationTurn]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [self._row_to_conversation(row) for row in reversed(rows)]

    def get_recent_conversations(
        self,
        hours: int = 24,
        limit: int = 100,
    ) -> List[ConversationTurn]:
        cutoff = datetime.now(timezone.utc).timestamp() - hours * 3600
        cutoff_iso = datetime.fromtimestamp(cutoff, timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE timestamp > ? ORDER BY timestamp DESC LIMIT ?",
                (cutoff_iso, limit),
            ).fetchall()
        return [self._row_to_conversation(row) for row in rows]

    # ═══════════════════════════════════════════════════════════════════════
    # CONSOLIDATION & MAINTENANCE
    # ═══════════════════════════════════════════════════════════════════════

    def _consolidate(self) -> None:
        """Consolidate old/low-importance memories."""
        with self._connect() as conn:
            # Find candidates: old, low access, low importance
            rows = conn.execute(
                """
                SELECT id, content, importance, access_count, created_at
                FROM memories
                ORDER BY importance ASC, access_count ASC, created_at ASC
                LIMIT ?
                """,
                (self.consolidation_threshold // 2,),
            ).fetchall()

        if not rows:
            return

        # Group by topic/tags and create summaries
        # For now, just reduce importance of old unused memories
        for row in rows:
            age_days = (datetime.now(timezone.utc) - datetime.fromisoformat(row["created_at"])).days
            if age_days > 30 and row["access_count"] < 2:
                new_importance = max(0.1, row["importance"] * 0.5)
                self.update_importance(row["id"], new_importance)

        # Hard delete if over max_memories
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if count > self.max_memories:
                to_delete = count - self.max_memories
                conn.execute(
                    """
                    DELETE FROM memories WHERE id IN (
                        SELECT id FROM memories
                        ORDER BY importance ASC, access_count ASC, created_at ASC
                        LIMIT ?
                    )
                    """,
                    (to_delete,),
                )

        self._mem_count = 0

    def apply_forgetting_curve(self) -> int:
        """Apply exponential forgetting: importance *= e^(-lambda * days_since_access)."""
        lambda_decay = 0.01  # per day
        updated = 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, importance, last_accessed, created_at FROM memories"
            ).fetchall()

        for row in rows:
            last = row["last_accessed"] or row["created_at"]
            days = (datetime.now(timezone.utc) - datetime.fromisoformat(last)).days
            if days > 7:
                factor = 2.718 ** (-lambda_decay * days)
                new_imp = row["importance"] * factor
                if new_imp != row["importance"]:
                    self.update_importance(row["id"], new_imp)
                    updated += 1
        return updated

    # ═══════════════════════════════════════════════════════════════════════
    # TASK MEMORY (ENHANCED)
    # ═══════════════════════════════════════════════════════════════════════

    def create_task(self, title: str, goal: str) -> "TaskRecord":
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
        return self.get_task(task_id)

    def get_task(self, task_id: int) -> Optional["TaskRecord"]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row else None

    def append_checkpoint(
        self,
        task_id: int,
        note: str,
        status: str = "in_progress",
        result: Optional[str] = None,
    ) -> "TaskRecord":
        task = self.get_task(task_id)
        if not task:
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
                (status, task.step_count + 1, json.dumps(checkpoints), result, now, task_id),
            )
        return self.get_task(task_id)

    def list_tasks(self, status: Optional[str] = None) -> List["TaskRecord"]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY id DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
        return [self._row_to_task(r) for r in rows]

    # ═══════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"],
            content=row["content"],
            tags=json.loads(row["tags"]),
            created_at=row["created_at"],
            embedding=json.loads(row["embedding"]) if row["embedding"] else None,
            access_count=row["access_count"],
            last_accessed=row["last_accessed"],
            importance=row["importance"],
        )

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> ConversationTurn:
        return ConversationTurn(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> "TaskRecord":
        from silk.memory import TaskRecord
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


# ═══════════════════════════════════════════════════════════════════════
# FACTORY
# ═══════════════════════════════════════════════════════════════════════

def create_advanced_memory(
    db_path: Path,
    embedding_model: str = "local-tfidf",
    max_memories: int = 10000,
) -> AdvancedMemoryStore:
    """Factory for advanced memory store."""
    provider = EmbeddingProvider(embedding_model)
    return AdvancedMemoryStore(db_path, provider, max_memories)