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
from dataclasses import dataclass, field
from math import ceil
from typing import Optional

import numpy as np
from sqlalchemy import text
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
    blur_score: float = 0.0
    pose_yaw: Optional[float] = None


@dataclass
class WithinEventCluster:
    """Temporary group produced by within-event DBSCAN."""
    temp_id: str
    face_ids: list[str]
    centroid: np.ndarray
    best_score: float
    best_face_id: str
    best_frontal_emb: Optional[np.ndarray] = None   # best quality frontal embedding in this group
    best_left_emb:    Optional[np.ndarray] = None   # best quality left-profile embedding
    best_right_emb:   Optional[np.ndarray] = None   # best quality right-profile embedding
    pose_quality: dict = field(default_factory=dict)  # {pose_type: quality_score} for anchor upsert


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


# ── Face quality helpers ───────────────────────────────────────────────────────

def _face_quality_score(f: FaceRecord, for_anchor: bool = False) -> float:
    """
    Composite quality score for representative-face selection and anchor eligibility.

    for_anchor=False (default): includes frontality penalty so the centroid representative
      prefers faces closer to frontal view.
      frontality = max(0, 1 - |yaw| / 90)  → 1.0 at frontal, 0.0 at yaw=90°

    for_anchor=True: drops the frontality penalty so profile faces score fairly within
      their own pose bucket — we want strong profile anchors, not just weak frontal ones.

    blur_norm = min(blur_score, 200) / 200
    Falls back gracefully when pose_yaw or blur_score are unavailable.
    """
    blur_norm = min(f.blur_score, 200.0) / 200.0
    if for_anchor:
        return f.detection_score * blur_norm
    frontality = max(0.0, 1.0 - abs(f.pose_yaw) / 90.0) if f.pose_yaw is not None else 0.5
    return f.detection_score * frontality * blur_norm


# ── Within-event DBSCAN ───────────────────────────────────────────────────────

def group_faces_within_event(faces: list[FaceRecord], eps: Optional[float] = None) -> list[WithinEventCluster]:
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
    eps = eps if eps is not None else settings.dbscan_eps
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

        # O(N) grouping — build index map once instead of O(N×K) scan
        shard_index_map: dict[int, list[int]] = {}
        for i, s in enumerate(shard_labels):
            shard_index_map.setdefault(int(s), []).append(i)

        shard_groups: list[list[int]] = []
        for shard_id, indices in shard_index_map.items():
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
        best = max(group_faces, key=_face_quality_score)

        # Best embedding per pose bucket — used for pose-aware anchor search.
        # Uses for_anchor=True so profile faces score fairly within their bucket.
        pose_best: dict[str, tuple[float, np.ndarray]] = {}
        for idx in indices:
            face = faces[idx]
            pt = _pose_type(face.pose_yaw)
            q = _face_quality_score(face, for_anchor=True)
            prev = pose_best.get(pt)
            if prev is None or q > prev[0]:
                pose_best[pt] = (q, embeddings[idx].copy())

        clusters.append(WithinEventCluster(
            temp_id=str(uuid.uuid4()),
            face_ids=[f.face_id for f in group_faces],
            centroid=centroid,
            best_score=best.detection_score,
            best_face_id=best.face_id,
            best_frontal_emb=pose_best.get("frontal",      (0, None))[1],
            best_left_emb   =pose_best.get("left_profile", (0, None))[1],
            best_right_emb  =pose_best.get("right_profile",(0, None))[1],
            pose_quality={pt: q for pt, (q, _) in pose_best.items()},
        ))

    logger.info(
        "Within-event clustering: %d faces → %d groups (eps=%.2f)",
        len(faces), len(clusters), eps,
    )
    return clusters


# ── Safety & re-ranking helpers ───────────────────────────────────────────────

def _cluster_safe_to_merge(
    session: Session,
    candidate_cluster_id: str,
    incoming_embedding: np.ndarray,
    max_radius: float,
) -> bool:
    """
    Safety guard: reject a cross-event merge if the incoming embedding is too far
    from the candidate cluster's centroid. Prevents identity collapse where a noisy
    or occluded face pulls an unrelated cluster into the same identity.

    Returns True (safe) when:
      - The cluster centroid cannot be fetched (new / not yet in DB)
      - cosine_distance(incoming, centroid) <= max_radius
    """
    row = session.execute(
        text("SELECT centroid FROM clusters WHERE id = :cid"),
        {"cid": uuid.UUID(candidate_cluster_id)},
    ).fetchone()
    if row is None:
        return True
    raw = row.centroid
    if isinstance(raw, str):
        import json
        raw = json.loads(raw)
    centroid = np.array(raw, dtype=np.float32)
    centroid /= max(np.linalg.norm(centroid), 1e-8)
    cosine_dist = 1.0 - float(np.dot(incoming_embedding, centroid))
    return cosine_dist <= max_radius


def _rerank_candidates(
    candidates: dict[str, float],
    query_pose: str,
    session: Session,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    """
    Re-rank ANN candidates by cosine similarity + pose agreement bonus.

    Takes the top (top_n * 2) candidates by raw similarity, fetches the best
    anchor pose type for each cluster, and awards +0.05 if it matches query_pose.
    Returns top_n results sorted by adjusted score descending.
    """
    top_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[: top_n * 2]
    scored: list[tuple[str, float]] = []
    for cid, sim in top_candidates:
        try:
            rows = session.execute(
                text("SELECT pose_type FROM cluster_anchors WHERE cluster_id = :cid"),
                {"cid": uuid.UUID(cid)},
            ).fetchall()
            anchor_poses = {r.pose_type for r in rows}
        except Exception:
            anchor_poses = set()
        pose_bonus = 0.05 if query_pose in anchor_poses else 0.0
        scored.append((cid, sim + pose_bonus))
    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_n]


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
        # 1. Check pending (same-batch) clusters first.
        # Use dedicated same_event_merge_threshold (60%) — the old formula `threshold * 0.90`
        # computed 34.2% which was re-merging DBSCAN-separated groups of different people.
        match: Optional[tuple[str, float]] = None
        same_event_threshold = settings.same_event_merge_threshold
        if pending_ids:
            sims = pending_mat @ wc.centroid          # (P,) — no vstack per iteration
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) >= same_event_threshold:
                match = (pending_ids[best_idx], float(sims[best_idx]))

        # 2. Cross-event dual ANN — centroid search + pose-aware anchor search.
        #    Centroid search: stable identities with well-settled centroids.
        #    Anchor search:   one query per pose bucket so each embedding is compared
        #                     against its own type of anchors, not a blended centroid.
        if match is None:
            centroid_hits = backend.search_clusters(
                session, wc.centroid,
                k=settings.cluster_centroid_k,
                min_similarity=threshold,
            )

            # Fast path: strong centroid match → skip anchor searches and reranking entirely.
            # Anchor searches recover weak/missing centroid matches (cross-pose, new cluster, profile
            # faces querying a frontal-dominant centroid). When the centroid already exceeds
            # strong_centroid_threshold they add no value — only the safety guard still runs.
            if centroid_hits and centroid_hits[0][1] >= settings.strong_centroid_threshold:
                best_cid = str(centroid_hits[0][0])
                best_sim = centroid_hits[0][1]
                if _cluster_safe_to_merge(session, best_cid, wc.centroid, settings.cluster_max_radius):
                    match = (best_cid, best_sim)
            else:
                # Slow path: pose-aware anchor search + rerank for weak/absent centroid matches.
                anchor_hits_all: dict[str, float] = {}

                pose_queries = []
                if wc.best_frontal_emb is not None:
                    pose_queries.append(("frontal",       wc.best_frontal_emb))
                if wc.best_left_emb is not None:
                    pose_queries.append(("left_profile",  wc.best_left_emb))
                if wc.best_right_emb is not None:
                    pose_queries.append(("right_profile", wc.best_right_emb))

                for pose_type, query_emb in pose_queries:
                    hits = backend.search_anchors(
                        session, query_emb,
                        k=settings.cluster_anchor_k,
                        min_similarity=_pose_threshold(pose_type, pose_type),
                    )
                    for cid, sim in hits:
                        anchor_hits_all[str(cid)] = max(anchor_hits_all.get(str(cid), 0.0), sim)

                # Cross-pose anchor searches: profile → frontal and frontal → profile.
                # This is the critical fix for the "side-profile creates new cluster" bug:
                # when an existing cluster has only frontal anchors (common for first-event),
                # a profile-only query group finds nothing in same-pose searches above.
                # ArcFace cross-pose similarity is lower (~0.38–0.44), so threshold_cross_pose (0.40)
                # is the right gate — stricter than mirror (0.35), looser than same-pose (0.45+).
                cross_thr = settings.threshold_cross_pose
                for emb in (wc.best_left_emb, wc.best_right_emb):
                    if emb is not None:
                        for cid, sim in backend.search_anchors(
                            session, emb,
                            k=settings.cluster_anchor_k,
                            min_similarity=cross_thr,
                            pose_type="frontal",
                        ):
                            anchor_hits_all[str(cid)] = max(anchor_hits_all.get(str(cid), 0.0), sim)
                if wc.best_frontal_emb is not None:
                    for pt in ("left_profile", "right_profile"):
                        for cid, sim in backend.search_anchors(
                            session, wc.best_frontal_emb,
                            k=settings.cluster_anchor_k,
                            min_similarity=cross_thr,
                            pose_type=pt,
                        ):
                            anchor_hits_all[str(cid)] = max(anchor_hits_all.get(str(cid), 0.0), sim)

                # Left ↔ right profile cross-match at the mirror threshold.
                # Explicitly targets opposite-pose anchors: left emb → right_profile anchors only,
                # right emb → left_profile anchors only. This avoids false matches against frontal
                # anchors from unrelated people at the lenient 0.35 threshold.
                mirror_thr = settings.threshold_mirror_profile
                if wc.best_left_emb is not None:
                    for cid, sim in backend.search_anchors(
                        session, wc.best_left_emb,
                        k=settings.cluster_anchor_k,
                        min_similarity=mirror_thr,
                        pose_type="right_profile",
                    ):
                        anchor_hits_all[str(cid)] = max(anchor_hits_all.get(str(cid), 0.0), sim)
                if wc.best_right_emb is not None:
                    for cid, sim in backend.search_anchors(
                        session, wc.best_right_emb,
                        k=settings.cluster_anchor_k,
                        min_similarity=mirror_thr,
                        pose_type="left_profile",
                    ):
                        anchor_hits_all[str(cid)] = max(anchor_hits_all.get(str(cid), 0.0), sim)

                # Hybrid merge: centroid discounted to 0.85 so pose-matched anchor wins
                # in cross-pose recovery cases.
                merged: dict[str, float] = {}
                for cid, sim in centroid_hits:
                    merged[str(cid)] = max(merged.get(str(cid), 0.0), sim * 0.85)
                for cid, sim in anchor_hits_all.items():
                    merged[str(cid)] = max(merged.get(str(cid), 0.0), sim)

                if merged:
                    # Dominant pose: prefer frontal for re-ranking tie-breaking
                    if wc.best_frontal_emb is not None:
                        dominant_pose = "frontal"
                    elif wc.best_left_emb is not None:
                        dominant_pose = "left_profile"
                    else:
                        dominant_pose = "right_profile"

                    reranked = _rerank_candidates(merged, dominant_pose, session)
                    if reranked:
                        best_cid, best_sim = reranked[0]
                        # Safety guard: reject if incoming is too far from the candidate centroid
                        if _cluster_safe_to_merge(
                            session, best_cid, wc.centroid, settings.cluster_max_radius
                        ):
                            match = (best_cid, best_sim)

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


# ── Centroid update helpers ───────────────────────────────────────────────────

def weighted_centroid(
    existing: np.ndarray, n_existing: int,
    incoming: np.ndarray, n_incoming: int,
) -> np.ndarray:
    """Weighted average, re-normalised."""
    merged = (existing * n_existing + incoming * n_incoming) / (n_existing + n_incoming)
    merged /= max(np.linalg.norm(merged), 1e-8)
    return merged


def ema_centroid(
    existing: np.ndarray,
    incoming: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """
    Exponential Moving Average centroid update, re-normalised.
    new = alpha * incoming + (1 - alpha) * existing
    Prevents early events from dominating the centroid over many events.
    alpha=0.3 → new event contributes 30%, prior history 70%.
    """
    merged = alpha * incoming + (1.0 - alpha) * existing
    merged /= max(np.linalg.norm(merged), 1e-8)
    return merged


# ── Anchor helpers ────────────────────────────────────────────────────────────

def _pose_type(pose_yaw: Optional[float]) -> str:
    """Classify yaw angle into a pose bucket. None → 'frontal' as safe default."""
    if pose_yaw is None:
        return "frontal"
    if abs(pose_yaw) <= 30.0:
        return "frontal"
    return "left_profile" if pose_yaw < 0 else "right_profile"


def _pose_threshold(query_pose: str, anchor_pose: str) -> float:
    """
    Cosine similarity threshold for matching query_pose → anchor_pose.
    ArcFace similarity drops with increasing yaw delta — mirror profiles need the most lenient gate.
    """
    if query_pose == "frontal" and anchor_pose == "frontal":
        return settings.threshold_frontal_frontal
    if query_pose == anchor_pose:
        return settings.threshold_same_profile
    if {query_pose, anchor_pose} == {"left_profile", "right_profile"}:
        return settings.threshold_mirror_profile
    return settings.threshold_cross_pose


def _local_merge_check(
    session: Session,
    cluster_id: str,
    trigger_embedding: np.ndarray,
    min_similarity: float,
) -> list[str]:
    """
    Real-time soft merge triggered by a high-quality face.

    Searches the top-20 nearest clusters to trigger_embedding. For each strong
    candidate (similarity ≥ min_similarity, safety guard passes), records a SOFT
    MERGE in cluster_merges — does NOT update face.cluster_id.

    Fully reversible: DELETE the cluster_merges row to undo instantly.
    Compaction (face row update) happens later in nightly_recluster_event.

    Returns the list of cluster_ids that were soft-merged into cluster_id.
    """
    backend = get_vector_backend()
    neighbors = backend.search_clusters(
        session, trigger_embedding, k=20, min_similarity=min_similarity
    )

    merged_into: list[str] = []
    for candidate_cid, sim in neighbors:
        cid_str = str(candidate_cid)
        if cid_str == cluster_id:
            continue
        if not _cluster_safe_to_merge(session, cid_str, trigger_embedding, settings.cluster_max_radius):
            continue
        # Soft merge — write intent, leave face rows untouched
        session.execute(
            text(
                "INSERT INTO cluster_merges (loser_id, winner_id, similarity, reason) "
                "VALUES (:loser, :winner, :sim, 'local_refine') "
                "ON CONFLICT (loser_id) DO NOTHING"
            ),
            {"loser": uuid.UUID(cid_str), "winner": uuid.UUID(cluster_id), "sim": float(sim)},
        )
        merged_into.append(cid_str)
        logger.info(
            "local_merge_check: soft-merged cluster %s → %s (sim=%.3f)",
            cid_str, cluster_id, sim,
        )
    return merged_into


def _compact_soft_merges(session: Session, event_id: str) -> int:
    """
    Materialise confirmed soft merges into face.cluster_id for one event.

    Only compacts merges older than 1 hour — they've survived the monitoring window
    without being rolled back. After compaction, face rows carry the winner cluster_id
    directly (no join needed) and is_compacted is set to TRUE.

    Returns the number of face rows updated.
    """
    rows = session.execute(
        text(
            "SELECT cm.id, cm.loser_id, cm.winner_id "
            "FROM cluster_merges cm "
            "JOIN faces f ON f.cluster_id = cm.loser_id "
            "WHERE f.event_id = :eid "
            "  AND cm.is_compacted = FALSE "
            "  AND cm.merged_at < NOW() - INTERVAL '1 hour' "
            "LIMIT 1000"
        ),
        {"eid": uuid.UUID(event_id)},
    ).fetchall()

    if not rows:
        return 0

    updated = 0
    for row in rows:
        session.execute(
            text("UPDATE faces SET cluster_id = :winner WHERE cluster_id = :loser"),
            {"winner": row.winner_id, "loser": row.loser_id},
        )
        session.execute(
            text("UPDATE cluster_merges SET is_compacted = TRUE WHERE id = :id"),
            {"id": row.id},
        )
        updated += 1
    logger.info("_compact_soft_merges: compacted %d merges for event=%s", updated, event_id)
    return updated


def upsert_cluster_anchor(
    session: Session,
    cluster_id: str,
    pose_type: str,
    incoming_embedding: np.ndarray,
    incoming_quality: float,
) -> None:
    """
    Insert or replace the best-quality anchor for (cluster_id, pose_type).

    Replacement rule: only replace the stored embedding if incoming_quality
    exceeds the existing quality_score. This preserves anchor diversity —
    EMA is intentionally NOT used here because blending frontal + profile
    embeddings degrades the discriminative value of each anchor.
    """
    existing = session.execute(
        text(
            "SELECT id, quality_score FROM cluster_anchors "
            "WHERE cluster_id = :cid AND pose_type = :pt"
        ),
        {"cid": uuid.UUID(cluster_id), "pt": pose_type},
    ).fetchone()

    # Vector literal is inlined directly (digits/brackets/commas/dots/minus only — no injection risk).
    # Passing it as a bind param causes a psycopg2 syntax error because SQLAlchemy's text() parser
    # treats :emb as a named param and then sees ::vector as an unexpected token.
    emb_str = "[" + ",".join(f"{v:.8f}" for v in incoming_embedding.tolist()) + "]"
    if existing is None:
        session.execute(
            text(
                f"INSERT INTO cluster_anchors "
                f"(cluster_id, pose_type, embedding, quality_score, face_count) "
                f"VALUES (:cid, :pt, '{emb_str}'::vector, :qs, 1)"
            ),
            {"cid": str(cluster_id), "pt": pose_type, "qs": incoming_quality},
        )
    elif incoming_quality > float(existing.quality_score):
        session.execute(
            text(
                f"UPDATE cluster_anchors "
                f"SET embedding = '{emb_str}'::vector, quality_score = :qs, "
                f"face_count = face_count + 1, updated_at = NOW() "
                f"WHERE id = :id"
            ),
            {"qs": incoming_quality, "id": existing.id},
        )
    else:
        session.execute(
            text(
                "UPDATE cluster_anchors "
                "SET face_count = face_count + 1, updated_at = NOW() "
                "WHERE id = :id"
            ),
            {"id": existing.id},
        )
