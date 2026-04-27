"""
Clustering engine — simplified.

For a full event batch we run DBSCAN within the event first, then assign
each within-event cluster to a global cluster via pgvector ANN search. This
two-level approach means:
  - Within-event: DBSCAN produces tight groups quickly (small N)
  - Cross-event:  centroid similarity assigns to the right global cluster

Result: cluster_id is the stable person identity. event_id is stored on each
face row. Gallery = WHERE cluster_id = X, GROUP BY event_id.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Optional

import numpy as np
from sqlalchemy.orm import Session
from sklearn.cluster import DBSCAN

from app.config import get_settings
from app.core.vector_search import get_vector_backend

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

def assign_within_event_clusters(
    within_event_clusters: list[WithinEventCluster],
    session: Session,
) -> tuple[list[ClusterAssignment], list[ClusterUpdate]]:
    """
    Match each within-event group to an existing global cluster or create new.

    Uses pgvector ANN search on clusters.centroid — no in-memory centroid store.
    New clusters created within this batch are held in `pending` so they can be
    matched by subsequent groups in the same event before the DB flush.

    Returns:
      assignments — face_id → cluster_id mappings to write to DB
      updates     — centroid/count deltas to apply to Cluster rows
    """
    backend = get_vector_backend()
    threshold = 1.0 - settings.cluster_merge_threshold

    # Clusters created in this batch (not yet in DB): centroid kept in RAM
    # so intra-event groups can match each other without a DB round-trip.
    pending: dict[str, np.ndarray] = {}  # cluster_id → centroid

    assignments: list[ClusterAssignment] = []
    updates: list[ClusterUpdate] = []

    for wc in within_event_clusters:
        # 1. Check pending (same-batch) clusters first (brute-force, small N)
        match: Optional[tuple[str, float]] = None
        if pending:
            mat = np.vstack(list(pending.values()))
            ids = list(pending.keys())
            sims = mat @ wc.centroid
            best = int(np.argmax(sims))
            if float(sims[best]) >= threshold:
                match = (ids[best], float(sims[best]))

        # 2. Fall back to pgvector ANN on persisted clusters
        if match is None:
            results = backend.search_clusters(session, wc.centroid, k=1, min_similarity=threshold)
            if results:
                cid, sim = results[0]
                match = (str(cid), sim)

        if match:
            cluster_id, sim = match
            is_new = False
        else:
            cluster_id = str(uuid.uuid4())
            sim = 1.0
            is_new = True
            pending[cluster_id] = wc.centroid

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

        # Update pending centroid for next iteration in same batch
        if cluster_id in pending:
            pending[cluster_id] = wc.centroid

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
