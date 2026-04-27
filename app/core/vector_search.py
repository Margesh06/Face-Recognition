"""
Vector search abstraction — swap backend without touching clustering logic.

Current backend: pgvector IVFFlat on clusters.centroid (cosine distance).
Future backends: FAISS, Milvus — implement the same protocol.
"""

from __future__ import annotations

import uuid
from typing import Protocol, runtime_checkable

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


class PgvectorClusterSearch:
    """
    Queries clusters.centroid via pgvector IVFFlat (cosine distance).

    The vector literal is embedded directly in the SQL string (safe: only float
    digits, brackets, commas). This avoids psycopg2 text-parameter OID issues
    where CAST(:param AS vector) may fail to resolve the type correctly.

    SET ivfflat.probes is session-scoped (not LOCAL) so it applies reliably
    regardless of whether the caller has an explicit transaction block.
    """

    def __init__(self, probes: int) -> None:
        self.probes = probes

    def search_clusters(
        self,
        session: Session,
        query: np.ndarray,
        k: int,
        min_similarity: float,
    ) -> list[tuple[uuid.UUID, float]]:
        # Format: [v1,v2,...] — only digits/brackets/commas/dots/minus, no injection risk
        vec_str = "[" + ",".join(f"{v:.8f}" for v in query.tolist()) + "]"

        # Embed the vector literal directly — pgvector parses '[f,f,...]'::vector natively.
        # SET ivfflat.probes is session-scoped GUC; must be a separate execute call
        # (multi-statement text() blocks are not reliably supported by psycopg2).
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


# ── Module-level singleton ─────────────────────────────────────────────────────
# Replace the return value to swap backends (FAISS, Milvus, etc.).

_backend: VectorSearchBackend | None = None


def get_vector_backend() -> VectorSearchBackend:
    global _backend
    if _backend is None:
        _backend = PgvectorClusterSearch(probes=settings.pgvector_probes)
    return _backend
