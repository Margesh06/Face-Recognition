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
from math import ceil
from typing import Optional

import numpy as np
from sqlalchemy.orm import Session
from sklearn.cluster import DBSCAN, MiniBatchKMeans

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


# ── Sharding constants ────────────────────────────────────────────────────────

_DBSCAN_SHARD_THRESHOLD = 5_000   # below → single-pass DBSCAN unchanged
_DBSCAN_SHARD_SIZE      = 2_000   # target faces per shard
_MERGE_EPS_SLACK        = 0.05    # relaxed threshold; 0.05 catches profile/frontal pose splits
_MERGE_TOP_K            = 3       # max representatives per group for merge
_KMEANS_N_INIT          = 5       # KMeans restarts for stable shard boundaries
_MERGE_BATCH            = 1024    # rows per BLAS chunk in _merge_shard_groups


# ── Shard helpers ─────────────────────────────────────────────────────────────

def _dbscan_on_shard(
    embeddings: np.ndarray,
    indices: list[int],
    eps: float,
    min_samples: int,
) -> dict[int, list[int]]:
    """Run DBSCAN on a subset of embeddings; return groups keyed by global index."""
    sub = embeddings[indices]
    labels = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="cosine",
        algorithm="brute",
    ).fit_predict(sub)

    groups: dict[int, list[int]] = {}
    for local_i, lbl in enumerate(labels):
        key = lbl if lbl >= 0 else -(indices[local_i] + 1_000_000)
        groups.setdefault(key, []).append(indices[local_i])
    return groups


def _merge_shard_groups(
    all_groups: list[list[int]],
    embeddings: np.ndarray,
    eps: float,
) -> list[list[int]]:
    """
    Merge groups that were split across shard boundaries.

    For each group we build up to (_MERGE_TOP_K + 1) representatives:
      - the L2-normalised group centroid
      - up to _MERGE_TOP_K embeddings with the highest L2-norm
        (higher norm → sharper ArcFace detection → better representatives)

    Two groups are merged when any representative pair has cosine similarity
    >= (1 - eps - _MERGE_EPS_SLACK).
    """
    n = len(all_groups)
    if n == 0:
        return []

    # Build representative matrices for each group
    reps: list[np.ndarray] = []
    for group in all_groups:
        grp_embs = embeddings[group]                          # (g, 512)
        centroid = grp_embs.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)

        k = min(_MERGE_TOP_K, len(group))
        norms = np.linalg.norm(grp_embs, axis=1)
        top_k_local = np.argsort(norms)[-k:]
        top_k_embs = grp_embs[top_k_local]                   # (k, 512)

        reps.append(np.vstack([centroid[np.newaxis], top_k_embs]))  # (1+k, 512)

    # Union-Find
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    threshold = 1.0 - eps - _MERGE_EPS_SLACK

    # Batch matmul: stack group centroids (reps[i][0]) into (G, 512), then compute
    # similarity in row-chunks via BLAS — replaces O(G²) Python loop with vectorised ops.
    # Centroid comparison is sufficient here; _MERGE_EPS_SLACK adds slack for pose splits.
    centroid_mat = np.vstack([r[0] for r in reps])   # (G, 512) float32

    for batch_start in range(0, n, _MERGE_BATCH):
        batch_end = min(batch_start + _MERGE_BATCH, n)
        chunk = centroid_mat[batch_start:batch_end]   # (B, 512)
        sims = chunk @ centroid_mat.T                  # (B, G) — one BLAS call

        # Only upper triangle (j > i) to avoid processing each pair twice
        rows, cols = np.where(sims >= threshold)
        for row, col in zip(rows, cols):
            i = batch_start + int(row)
            j = int(col)
            if j <= i:
                continue
            if find(i) != find(j):
                union(i, j)

    # Consolidate
    merged: dict[int, list[int]] = {}
    for i, group in enumerate(all_groups):
        root = find(i)
        merged.setdefault(root, []).extend(group)
    return list(merged.values())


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

    n = len(faces)
    eps = settings.dbscan_eps
    min_samples = settings.dbscan_min_samples

    if n <= _DBSCAN_SHARD_THRESHOLD:
        # ── Small event: single-pass DBSCAN (unchanged behaviour) ─────────────
        labels = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1,
        ).fit_predict(embeddings)

        groups_map: dict[int, list[int]] = {}
        for i, lbl in enumerate(labels):
            key = lbl if lbl >= 0 else -(i + 1_000_000)
            groups_map.setdefault(key, []).append(i)
        # Post-DBSCAN merge: recovers same-person clusters split by pose variation
        final_groups = _merge_shard_groups(list(groups_map.values()), embeddings, eps)

    else:
        # ── Large event: KMeans sharding → per-shard DBSCAN → merge ──────────
        K = ceil(n / _DBSCAN_SHARD_SIZE)
        logger.info(
            "Large event: %d faces → KMeans sharding into %d shards (eps=%.2f)",
            n, K, eps,
        )
        shard_labels = MiniBatchKMeans(
            n_clusters=K,
            batch_size=min(10_000, n),
            n_init=_KMEANS_N_INIT,
            random_state=42,
        ).fit_predict(embeddings)

        shard_groups: list[list[int]] = []
        for shard_id in range(K):
            indices = [i for i, s in enumerate(shard_labels) if s == shard_id]
            if indices:
                groups = _dbscan_on_shard(embeddings, indices, eps, min_samples)
                shard_groups.extend(groups.values())

        final_groups = _merge_shard_groups(shard_groups, embeddings, eps)

    clusters: list[WithinEventCluster] = []
    for indices in final_groups:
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
        "Within-event clustering: %d faces → %d groups (eps=%.2f)",
        len(faces), len(clusters), eps,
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
    # Use parallel list + pre-stacked matrix so the matmul doesn't require
    # an np.vstack rebuild on every group iteration.
    pending_ids:  list[str]            = []
    pending_rows: list[np.ndarray]     = []   # each entry: (512,) centroid
    pending_mat:  Optional[np.ndarray] = None  # (P, 512) — rebuilt only when P grows

    assignments: list[ClusterAssignment] = []
    updates: list[ClusterUpdate] = []

    for wc in within_event_clusters:
        # 1. Check pending (same-batch) clusters first — pending_mat already stacked
        match: Optional[tuple[str, float]] = None
        if pending_ids:
            sims = pending_mat @ wc.centroid          # (P,) — no vstack per iteration
            best = int(np.argmax(sims))
            if float(sims[best]) >= threshold:
                match = (pending_ids[best], float(sims[best]))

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
            # Append to running list and re-stack — only happens once per new person,
            # so cost is amortised across the entire within_event_clusters loop.
            pending_ids.append(cluster_id)
            pending_rows.append(wc.centroid)
            pending_mat = np.vstack(pending_rows)   # (P, 512)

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
