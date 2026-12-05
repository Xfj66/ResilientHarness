import hashlib
import json
import math
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False


@dataclass
class WorkflowRecord:
    """Cross-session workflow memory record."""

    record_id: str
    task_intent: str
    tool_chain: list[str]
    pitfalls: list[str]
    summary: str
    success_count: int = 1
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FallbackHashEmbedder:
    """
    Zero-dependency deterministic local feature-hash embedder (256 dimensions).
    Works offline and in unit tests out of the box; substitute OpenAIEmbeddings /
    HuggingFaceEmbeddings in production or evaluation.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        # Tokenize Latin words and Chinese bi-grams
        tokens = re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]{1,2}", text.lower())
        if not tokens:
            return vec
        for tok in tokens:
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class HybridMemoryStore:
    """
    Dual-track hybrid storage engine:
    - Track 1 (SQLite): structured workflows, pitfalls, reuse counts, keyword and tool-pattern matching.
    - Track 2 (Qdrant): task-intent vectors for dense semantic similarity search.
    - Fusion: weighted hybrid ranking (semantic similarity + keyword overlap + reuse confidence boost).
    """

    COLLECTION_NAME = "agent_workflow_memories"

    def __init__(
        self,
        sqlite_path: str = "data/memory/workflows.db",
        qdrant_path: str = "data/memory/qdrant",
        embedder: Embeddings | None = None,
        vector_dim: int = 256,
    ) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or FallbackHashEmbedder(dim=vector_dim)
        self.vector_dim = vector_dim

        self._init_sqlite()
        self.qdrant: Any = None
        if HAS_QDRANT:
            Path(qdrant_path).mkdir(parents=True, exist_ok=True)
            self.qdrant = QdrantClient(path=qdrant_path)
            self._init_qdrant()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS workflow_memories (
                    record_id TEXT PRIMARY KEY,
                    task_intent TEXT NOT NULL,
                    tool_chain_json TEXT NOT NULL,
                    pitfalls_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    success_count INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def _init_qdrant(self) -> None:
        if self.qdrant is None:
            return
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.COLLECTION_NAME not in collections:
            self.qdrant.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(size=self.vector_dim, distance=Distance.COSINE),
            )

    @staticmethod
    def _cosine_sim(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or not a:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    @staticmethod
    def _lexical_overlap(query: str, target: str) -> float:
        q_tokens = set(re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]{1,2}", query.lower()))
        t_tokens = set(re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]{1,2}", target.lower()))
        if not q_tokens or not t_tokens:
            return 0.0
        return len(q_tokens & t_tokens) / len(q_tokens)

    def upsert_workflow(
        self,
        task_intent: str,
        tool_chain: list[str],
        pitfalls: list[str],
        summary: str,
        dedup_threshold: float = 0.92,
    ) -> str:
        """
        Write a workflow memory: if a highly similar task already exists (> 0.92), merge pitfalls
        and increment success_count so long-running stores do not accumulate redundant entries.
        """
        now = datetime.now(timezone.utc).isoformat()
        query_vec = self.embedder.embed_query(task_intent)

        # Check for a highly similar existing workflow to merge into
        existing_hits = self.search_workflows(task_intent, top_k=1, min_score=dedup_threshold)
        if existing_hits:
            top_rec, _ = existing_hits[0]
            merged_pitfalls = list(dict.fromkeys(top_rec.pitfalls + pitfalls))[-5:]
            new_count = top_rec.success_count + 1
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE workflow_memories
                    SET tool_chain_json = ?, pitfalls_json = ?, summary = ?,
                        success_count = ?, updated_at = ?
                    WHERE record_id = ?
                    """,
                    (
                        json.dumps(tool_chain, ensure_ascii=False),
                        json.dumps(merged_pitfalls, ensure_ascii=False),
                        summary,
                        new_count,
                        now,
                        top_rec.record_id,
                    ),
                )
            return top_rec.record_id

        record_id = str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_memories (
                    record_id, task_intent, tool_chain_json, pitfalls_json,
                    summary, embedding_json, success_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    record_id,
                    task_intent,
                    json.dumps(tool_chain, ensure_ascii=False),
                    json.dumps(pitfalls, ensure_ascii=False),
                    summary,
                    json.dumps(query_vec),
                    now,
                    now,
                ),
            )

        if self.qdrant is not None:
            self.qdrant.upsert(
                collection_name=self.COLLECTION_NAME,
                points=[
                    PointStruct(
                        id=record_id,
                        vector=query_vec,
                        payload={"task_intent": task_intent, "updated_at": now},
                    )
                ],
            )
        return record_id

    def search_workflows(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.30,
    ) -> list[tuple[WorkflowRecord, float]]:
        """Dual-track retrieval and hybrid re-ranking: vector semantic score (0.7) + SQLite keyword score (0.3) + reuse-frequency nudge."""
        query_vec = self.embedder.embed_query(query)
        vector_scores: dict[str, float] = {}

        # Track 1: Qdrant vector search
        if self.qdrant is not None:
            hits = self.qdrant.search(
                collection_name=self.COLLECTION_NAME,
                query_vector=query_vec,
                limit=max(top_k * 3, 10),
            )
            for hit in hits:
                vector_scores[str(hit.id)] = float(hit.score)

        # Track 2: read SQLite metadata and apply hybrid scoring
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workflow_memories").fetchall()

        scored_results: list[tuple[WorkflowRecord, float]] = []
        for row in rows:
            rid = row["record_id"]
            if rid in vector_scores:
                v_score = vector_scores[rid]
            else:
                stored_vec = json.loads(row["embedding_json"])
                v_score = self._cosine_sim(query_vec, stored_vec)

            l_score = self._lexical_overlap(query, row["task_intent"])
            # More prior successful reuses grant up to +0.08 confidence boost
            freq_boost = min(0.08, 0.02 * (row["success_count"] - 1))
            final_score = 0.7 * v_score + 0.3 * l_score + freq_boost

            if final_score >= min_score:
                rec = WorkflowRecord(
                    record_id=rid,
                    task_intent=row["task_intent"],
                    tool_chain=json.loads(row["tool_chain_json"]),
                    pitfalls=json.loads(row["pitfalls_json"]),
                    summary=row["summary"],
                    success_count=row["success_count"],
                    updated_at=row["updated_at"],
                )
                scored_results.append((rec, round(final_score, 4)))

        scored_results.sort(key=lambda x: x[1], reverse=True)
        return scored_results[:top_k]
