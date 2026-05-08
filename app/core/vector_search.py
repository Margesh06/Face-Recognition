"""
Vector search abstraction — swap backend without touching clustering logic.

Current backend: pgvector HNSW on clusters.centroid (cosine distance).
Fallback: IVFFlat (probes-based) for older deployments.
Future backends: FAISS, Milvus — implement the same protocol.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings

settings = get_settings()


@runtime_checkable
class VectorSearchBackend(Protocol):
    def search_clusters(
        self,
        session: Session,
        query: np.ndarray,       # (512,) float32, L2-normalised
        k: int,
        min_similarity: float,
    ) -> list[tuple[uuid.UUID, float]]:
        """Return up to k (cluster_id, cosine_similarity) pairs above threshold."""
        ...

    def search_clusters_batch(
        self,
        session: Session,
        queries: np.ndarray,     # (Q, 512) float32, L2-normalised
        k: int,
        min_similarity: float,
    ) -> list[list[tuple[uuid.UUID, float]]]:
        """Batch top-k search for Q query vectors. Returns list of Q result lists."""
        ...

    def search_anchors(
        self,
        session: Session,
        query: np.ndarray,       # (512,) float32, L2-normalised
        k: int,
        min_similarity: float,
        pose_type: Optional[str] = None,   # if set, restrict to this pose bucket
    ) -> list[tuple[uuid.UUID, float]]:
        """
        Search cluster_anchors HNSW index.
        Fetches k*3 anchor rows (simple ORDER BY, no GROUP BY so HNSW works efficiently),
        deduplicates by cluster_id in Python, returns top-k (cluster_id, max_sim) pairs.
        When pose_type is provided, only anchors of that pose bucket are searched.
        """
        ...

    def search_anchors_batch(
        self,
        session: Session,
        queries: np.ndarray,     # (Q, 512) float32, L2-normalised
        k: int,
        min_similarity: float,
    ) -> list[list[tuple[uuid.UUID, float]]]:
        """Batch anchor search. Returns list of Q result lists."""
        ...


class PgvectorClusterSearch:
    """
    Queries clusters.centroid via pgvector HNSW (cosine distance).

    The vector literal is embedded directly in the SQL string (safe: only float
    digits, brackets, commas). This avoids psycopg2 text-parameter OID issues
    where CAST(:param AS vector) may fail to resolve the type correctly.

    SET hnsw.ef_search is session-scoped so it applies reliably regardless of
    whether the caller has an explicit transaction block.
    For deployments still using IVFFlat, pgvector_probes is used as fallback.
    """

    def __init__(self, probes: int, ef_search: int) -> None:
        self.probes = probes
        self.ef_search = ef_search

    def search_clusters(
        self,
        session: Session,
        query: np.ndarray,
        k: int,
        min_similarity: float,
    ) -> list[tuple[uuid.UUID, float]]:
        # Format: [v1,v2,...] — only digits/brackets/commas/dots/minus, no injection risk
        vec_str = "[" + ",".join(f"{v:.8f}" for v in query.tolist()) + "]"

        # Set both HNSW and IVFFlat GUCs — whichever index exists will use the right one.
        session.execute(text(f"SET hnsw.ef_search = {self.ef_search}"))
        session.execute(text(f"SET ivfflat.probes = {self.probes}"))
        rows = session.execute(
            text(f"""
                SELECT id,
                       1.0 - (centroid <=> '{vec_str}'::vector) AS similarity
                FROM   clusters
                ORDER BY centroid <=> '{vec_str}'::vector
                LIMIT  {k}
            """)
        ).fetchall()

        return [
            (row.id, float(row.similarity))
            for row in rows
            if float(row.similarity) >= min_similarity
        ]

    def search_clusters_batch(
        self,
        session: Session,
        queries: np.ndarray,
        k: int,
        min_similarity: float,
    ) -> list[list[tuple[uuid.UUID, float]]]:
        """
        Batch top-k search using LATERAL joins — one DB round-trip per 200 queries
        instead of one per query. Reduces 50K individual calls to ~250 batch calls.
        """
        _BATCH_CHUNK = 200
        all_results: list[list[tuple[uuid.UUID, float]]] = []

        session.execute(text(f"SET hnsw.ef_search = {self.ef_search}"))
        session.execute(text(f"SET ivfflat.probes = {self.probes}"))

        for start in range(0, len(queries), _BATCH_CHUNK):
            chunk = queries[start:start + _BATCH_CHUNK]

            # Build VALUES clause: (row_idx, '[v1,v2,...]'::vector)
            # Vector literals contain only digits/brackets/commas/dots/minus — no injection risk.
            values_parts = []
            for i, vec in enumerate(chunk):
                vec_str = "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]"
                values_parts.append(f"({i}, '{vec_str}'::vector)")
            values_sql = ", ".join(values_parts)

            rows = session.execute(
                text(f"""
                    WITH queries(idx, vec) AS (VALUES {values_sql})
                    SELECT q.idx,
                           c.id,
                           1.0 - (c.centroid <=> q.vec) AS similarity
                    FROM   queries q
                    CROSS JOIN LATERAL (
                        SELECT id, centroid
                        FROM   clusters
                        ORDER BY centroid <=> q.vec
                        LIMIT  {k}
                    ) c
                    WHERE  1.0 - (c.centroid <=> q.vec) >= :threshold
                    ORDER BY q.idx, similarity DESC
                """),
                {"threshold": min_similarity},
            ).fetchall()

            # Group results by query index within this chunk
            chunk_results: dict[int, list[tuple[uuid.UUID, float]]] = defaultdict(list)
            for row in rows:
                chunk_results[row.idx].append((row.id, float(row.similarity)))

            for i in range(len(chunk)):
                all_results.append(chunk_results.get(i, []))

        return all_results


    def search_anchors(
        self,
        session: Session,
        query: np.ndarray,
        k: int,
        min_similarity: float,
        pose_type: Optional[str] = None,
    ) -> list[tuple[uuid.UUID, float]]:
        """
        Query cluster_anchors HNSW with ORDER BY + LIMIT (no GROUP BY — keeps HNSW efficient).
        Fetch k*3 anchor rows, deduplicate by cluster_id in Python, return top-k.
        When pose_type is provided, restrict search to that pose bucket (used for mirror matching).
        """
        vec_str = "[" + ",".join(f"{v:.8f}" for v in query.tolist()) + "]"
        session.execute(text(f"SET hnsw.ef_search = {self.ef_search}"))
        pose_filter = f"WHERE pose_type = '{pose_type}'" if pose_type else ""
        rows = session.execute(
            text(f"""
                SELECT cluster_id,
                       1.0 - (embedding <=> '{vec_str}'::vector) AS similarity
                FROM   cluster_anchors
                {pose_filter}
                ORDER BY embedding <=> '{vec_str}'::vector
                LIMIT  {k * 3}
            """)
        ).fetchall()

        best: dict[uuid.UUID, float] = {}
        for row in rows:
            sim = float(row.similarity)
            if sim >= min_similarity and (row.cluster_id not in best or sim > best[row.cluster_id]):
                best[row.cluster_id] = sim

        candidates = sorted(best.items(), key=lambda x: x[1], reverse=True)
        return candidates[:k]

    def search_anchors_batch(
        self,
        session: Session,
        queries: np.ndarray,
        k: int,
        min_similarity: float,
    ) -> list[list[tuple[uuid.UUID, float]]]:
        """
        Batch anchor search using LATERAL joins — one round-trip per 200 queries.
        Uses simple ORDER BY + LIMIT in the LATERAL subquery so HNSW index is hit efficiently.
        Deduplicates by cluster_id per query in Python.
        """
        _BATCH_CHUNK = 200
        all_results: list[list[tuple[uuid.UUID, float]]] = []

        session.execute(text(f"SET hnsw.ef_search = {self.ef_search}"))

        for start in range(0, len(queries), _BATCH_CHUNK):
            chunk = queries[start:start + _BATCH_CHUNK]

            values_parts = []
            for i, vec in enumerate(chunk):
                vec_str = "[" + ",".join(f"{v:.6f}" for v in vec.tolist()) + "]"
                values_parts.append(f"({i}, '{vec_str}'::vector)")
            values_sql = ", ".join(values_parts)

            rows = session.execute(
                text(f"""
                    WITH queries(idx, vec) AS (VALUES {values_sql})
                    SELECT q.idx,
                           a.cluster_id,
                           1.0 - (a.embedding <=> q.vec) AS similarity
                    FROM   queries q
                    CROSS JOIN LATERAL (
                        SELECT cluster_id, embedding
                        FROM   cluster_anchors
                        ORDER BY embedding <=> q.vec
                        LIMIT  {k * 3}
                    ) a
                    WHERE  1.0 - (a.embedding <=> q.vec) >= :threshold
                    ORDER BY q.idx, similarity DESC
                """),
                {"threshold": min_similarity},
            ).fetchall()

            chunk_best: dict[int, dict[uuid.UUID, float]] = defaultdict(dict)
            for row in rows:
                sim = float(row.similarity)
                if sim > chunk_best[row.idx].get(row.cluster_id, -1.0):
                    chunk_best[row.idx][row.cluster_id] = sim

            for i in range(len(chunk)):
                per_cluster = chunk_best.get(i, {})
                sorted_r = sorted(per_cluster.items(), key=lambda x: x[1], reverse=True)
                all_results.append(sorted_r[:k])

        return all_results


# ── Module-level singleton ─────────────────────────────────────────────────────
# Replace the return value to swap backends (FAISS, Milvus, etc.).

_backend: VectorSearchBackend | None = None


def get_vector_backend() -> VectorSearchBackend:
    global _backend
    if _backend is None:
        _backend = PgvectorClusterSearch(
            probes=settings.pgvector_probes,
            ef_search=settings.pgvector_ef_search,
        )
    return _backend
