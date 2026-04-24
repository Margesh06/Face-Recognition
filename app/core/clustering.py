"""
Clustering engine — simplified.

One pass: for each new face embedding, search the FAISS index for the nearest
existing cluster centroid. If close enough → assign to that cluster. Otherwise
create a new cluster.

This is the "online" algorithm: works for both initial bulk import and
incremental event uploads without a separate merge step.

For a full event batch we also run DBSCAN within the event first, then assign
each within-event cluster to a global cluster. This two-level approach means:
  - Within-event: DBSCAN produces tight groups quickly (small N)
  - Cross-event:  centroid similarity assigns to the right global cluster

Result: cluster_id is the stable person identity. event_id is stored on each
face row. Gallery = WHERE cluster_id = X, GROUP BY event_id.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

import faiss
import numpy as np
from sklearn.cluster import DBSCAN

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class FaceRecord:
    face_id: str
    embedding: np.ndarray   # (512,) float32, L2-normalised
    detection_score: float


@dataclass
class WithinEventCluster:
    """Temporary group produced by within-event DBSCAN."""
    temp_id: str
    face_ids: list[str]
    centroid: np.ndarray
    best_score: float
    best_face_id: str


@dataclass
class ClusterAssignment:
    face_id: str
    cluster_id: str           # global Cluster.id (UUID string)
    is_new_cluster: bool
    similarity: float         # cosine sim to cluster centroid, 1.0 if new


@dataclass
class ClusterUpdate:
    """Delta to apply to a Cluster row after assignments."""
    cluster_id: str
    new_centroid: np.ndarray
    new_face_count: int
    new_event_id: Optional[str]  # set if this event is first time for this cluster


# ── Within-event DBSCAN ───────────────────────────────────────────────────────

def group_faces_within_event(faces: list[FaceRecord]) -> list[WithinEventCluster]:
    """
    DBSCAN over faces in one event → temporary within-event groups.
    Each group will then be matched against global clusters.
    """
    if not faces:
        return []

    embeddings = np.vstack([f.embedding for f in faces]).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= np.clip(norms, 1e-8, None)

    db = DBSCAN(
        eps=settings.dbscan_eps,
        min_samples=settings.dbscan_min_samples,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    labels = db.fit_predict(embeddings)

    # Group by label; noise points get unique negative keys
    groups: dict[int, list[int]] = {}
    for i, lbl in enumerate(labels):
        key = lbl if lbl >= 0 else -(i + 1_000_000)
        groups.setdefault(key, []).append(i)

    clusters: list[WithinEventCluster] = []
    for indices in groups.values():
        embs = embeddings[indices]
        centroid = embs.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)

        group_faces = [faces[i] for i in indices]
        best = max(group_faces, key=lambda f: f.detection_score)

        clusters.append(WithinEventCluster(
            temp_id=str(uuid.uuid4()),
            face_ids=[f.face_id for f in group_faces],
            centroid=centroid,
            best_score=best.detection_score,
            best_face_id=best.face_id,
        ))

    logger.info(
        "Within-event DBSCAN: %d faces → %d groups (eps=%.2f)",
        len(faces), len(clusters), settings.dbscan_eps,
    )
    return clusters


# ── Global cluster assignment ─────────────────────────────────────────────────

class GlobalClusterMatcher:
    """
    Holds all existing cluster centroids in a FAISS IndexFlatIP for fast
    cosine matching. Loaded once per Celery task run; updated as new clusters
    are created within the same batch.

    Why IndexFlatIP over brute-force numpy:
      - numpy vstack+matmul: O(N) every search, grows to ~500ms at 100k clusters
      - FAISS IndexFlatIP:   O(N) but BLAS-optimised, ~10x faster; at 1M clusters
        still <50ms on CPU. Swap to IVFFlat if you need sub-millisecond at 1M+.

    update() marks the index dirty and rebuilds before the next search because
    FAISS IndexFlatIP does not support in-place vector replacement.
    """

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._centroids: list[np.ndarray] = []   # kept for update support
        self._index: Optional[faiss.IndexFlatIP] = None
        self._dirty: bool = False

    # ── Build ─────────────────────────────────────────────────────────────────

    def _rebuild(self) -> None:
        if not self._centroids:
            self._index = None
            self._dirty = False
            return
        mat = np.vstack(self._centroids).astype(np.float32)
        idx = faiss.IndexFlatIP(mat.shape[1])
        idx.add(mat)
        self._index = idx
        self._dirty = False

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, pairs: list[tuple[str, np.ndarray]]) -> None:
        self._ids = [p for p, _ in pairs]
        self._centroids = [c.astype(np.float32) for _, c in pairs]
        self._rebuild()

    def find_nearest(self, query: np.ndarray) -> Optional[tuple[str, float]]:
        """
        Returns (cluster_id, cosine_similarity) of the nearest cluster,
        or None if similarity is below the merge threshold.
        """
        if not self._ids:
            return None
        if self._dirty:
            self._rebuild()
        if self._index is None:
            return None

        q = query.reshape(1, -1).astype(np.float32)
        scores, indices = self._index.search(q, 1)
        idx = int(indices[0][0])
        if idx == -1:
            return None

        sim = float(scores[0][0])
        if sim >= (1.0 - settings.cluster_merge_threshold):
            return self._ids[idx], sim
        return None

    def add(self, cluster_id: str, centroid: np.ndarray) -> None:
        """Add a brand-new cluster. Appends directly to FAISS — no rebuild."""
        c = centroid.astype(np.float32)
        self._ids.append(cluster_id)
        self._centroids.append(c)
        if self._index is None:
            self._index = faiss.IndexFlatIP(len(c))
        self._index.add(c.reshape(1, -1))

    def update(self, cluster_id: str, new_centroid: np.ndarray) -> None:
        """Update centroid of an existing cluster. Marks index for lazy rebuild."""
        for i, cid in enumerate(self._ids):
            if cid == cluster_id:
                self._centroids[i] = new_centroid.astype(np.float32)
                self._dirty = True
                return


def assign_within_event_clusters(
    within_event_clusters: list[WithinEventCluster],
    matcher: GlobalClusterMatcher,
) -> tuple[list[ClusterAssignment], list[ClusterUpdate]]:
    """
    Match each within-event group to an existing global cluster or create new.

    Returns:
      assignments — face_id → cluster_id mappings to write to DB
      updates     — centroid/count deltas to apply to Cluster rows
    """
    assignments: list[ClusterAssignment] = []
    updates: list[ClusterUpdate] = []

    for wc in within_event_clusters:
        match = matcher.find_nearest(wc.centroid)

        if match:
            cluster_id, sim = match
            is_new = False
        else:
            cluster_id = str(uuid.uuid4())
            sim = 1.0
            is_new = True
            matcher.add(cluster_id, wc.centroid)

        for face_id in wc.face_ids:
            assignments.append(ClusterAssignment(
                face_id=face_id,
                cluster_id=cluster_id,
                is_new_cluster=is_new,
                similarity=sim,
            ))

        updates.append(ClusterUpdate(
            cluster_id=cluster_id,
            new_centroid=wc.centroid,
            new_face_count=len(wc.face_ids),
            new_event_id=None,   # caller fills this in
        ))

        # Update in-place for next iteration in same batch
        matcher.update(cluster_id, wc.centroid)

    return assignments, updates


# ── Centroid merge helper ─────────────────────────────────────────────────────

def weighted_centroid(
    existing: np.ndarray, n_existing: int,
    incoming: np.ndarray, n_incoming: int,
) -> np.ndarray:
    """Weighted average, re-normalised."""
    merged = (existing * n_existing + incoming * n_incoming) / (n_existing + n_incoming)
    merged /= max(np.linalg.norm(merged), 1e-8)
    return merged
