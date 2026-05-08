"""
Celery tasks — simplified pipeline.

Flow for a new event upload:
  1. extract_faces_task (per photo)      → detect faces, store embeddings
  2. cluster_and_assign_task (per event) → DBSCAN within event, assign to
                                           global clusters via pgvector ANN,
                                           write cluster_id on each Face row

That's it. The cluster_id IS the person. No separate merge step.
"""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import cv2
import numpy as np
from celery import Celery
from celery.schedules import crontab
from sqlalchemy import select, text

from app.config import get_settings
import redis as redis_client

from app.core.clustering import (
    FaceRecord,
    assign_within_event_clusters,
    ema_centroid,
    group_faces_within_event,
    _cluster_safe_to_merge,
    _local_merge_check,
    _compact_soft_merges,
)
from app.core.face_extractor import extract_faces
from app.core.vector_search import get_vector_backend
from app.db import get_sync_session
from app.models import Cluster, Face, Photo
from app.storage.s3 import download_bytes, upload_bytes

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Shared helpers ────────────────────────────────────────────────────────────

def _chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def _upload_cluster_avatar(cluster_id: str, best_face_id: str) -> Optional[str]:
    """
    Download best face's photo, crop using stored bbox, upload to S3. Returns s3 key.
    Opens its own session so this is safe to call from ThreadPoolExecutor threads.
    """
    with get_sync_session() as session:
        face_row = session.get(Face, uuid.UUID(best_face_id))
        if not face_row:
            return None
        photo_row = session.get(Photo, face_row.photo_id)
        if not photo_row:
            return None
        s3_key = photo_row.s3_key
        bbox = (face_row.bbox_x, face_row.bbox_y, face_row.bbox_w, face_row.bbox_h)
    # Session closed — all S3/CPU work happens outside the session
    image_bytes = download_bytes(s3_key)
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    margin = 20
    x1 = max(0, int(bbox[0] * w) - margin)
    y1 = max(0, int(bbox[1] * h) - margin)
    x2 = min(w, int((bbox[0] + bbox[2]) * w) + margin)
    y2 = min(h, int((bbox[1] + bbox[3]) * h) + margin)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop_resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    _, crop_bytes = cv2.imencode(".jpg", crop_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    key = f"avatars/{cluster_id}.jpg"
    upload_bytes(bytes(crop_bytes), key, "image/jpeg")
    return key


# ── Celery app ────────────────────────────────────────────────────────────────

celery_app = Celery(
    "photocluster",
    broker=settings.redis_url,
    backend=settings.celery_result_backend,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_routes={
        "app.workers.celery_app.extract_faces_task":        {"queue": "extract"},
        "app.workers.celery_app.cluster_and_assign_task":   {"queue": "cluster"},
        "app.workers.celery_app.nightly_recluster_all":     {"queue": "cluster"},
        "app.workers.celery_app.nightly_recluster_event":   {"queue": "cluster"},
    },
    beat_schedule={
        "nightly-recluster": {
            "task": "app.workers.celery_app.nightly_recluster_all",
            "schedule": crontab(hour=2, minute=0),   # 02:00 UTC daily
        },
    },
)


# ── Task 1: Extract faces from one photo ─────────────────────────────────────

@celery_app.task(
    name="app.workers.celery_app.extract_faces_task",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    acks_late=True,
)
def extract_faces_task(self, photo_id: str) -> dict:
    """
    Download photo → InsightFace → persist Face rows (no cluster_id yet).
    Triggers cluster_and_assign_task when all photos in event are done.
    """
    try:
        with get_sync_session() as db:
            photo = db.get(Photo, uuid.UUID(photo_id))
            if not photo:
                return {"error": "photo not found"}
            photo.status = "processing"
            event_id = photo.event_id
            db.commit()

            image_bytes = download_bytes(photo.s3_key)

        result = extract_faces(image_bytes, photo_id)

        with get_sync_session() as db:
            photo = db.get(Photo, uuid.UUID(photo_id))

            if result.error:
                photo.status = "failed"
                db.commit()
                return {"photo_id": photo_id, "face_count": 0, "error": result.error}

            new_face_ids = []
            for det in result.faces:
                face_id = str(uuid.uuid4())
                face = Face(
                    id=uuid.UUID(face_id),
                    photo_id=photo.id,
                    event_id=event_id,           # ← stored directly on face
                    cluster_id=None,             # assigned in step 2
                    bbox_x=det.bbox[0],
                    bbox_y=det.bbox[1],
                    bbox_w=det.bbox[2],
                    bbox_h=det.bbox[3],
                    detection_score=det.detection_score,
                    embedding=det.embedding.tolist(),
                    is_low_quality=det.is_low_quality,
                    blur_score=det.blur_score,
                    brightness=det.brightness,
                    age_estimate=det.age_estimate,
                    gender_estimate=det.gender_estimate,
                    pose_yaw=det.pose_yaw,
                )
                db.add(face)
                new_face_ids.append((face_id, det.embedding))

            photo.status = "done"
            photo.face_count = len(result.faces)
            photo.width = result.image_width
            photo.height = result.image_height
            db.commit()

        # Atomically decrement Redis counter; trigger clustering when all photos done.
        # Counter is initialised by upload_photos() in main.py before tasks are queued.
        remaining = _redis.decr(f"photo-remaining:{str(event_id)}")
        if remaining == 0:
            logger.info("All photos done for event %s — triggering clustering", event_id)
            cluster_and_assign_task.apply_async(args=[str(event_id)], queue="cluster")
            _RECLUSTER_COUNTDOWN = 600   # seconds — wait for online clustering to finish
            lock_key = f"recluster-lock:{str(event_id)}"
            if _redis.set(lock_key, "1", nx=True, ex=_RECLUSTER_COUNTDOWN + 60):
                nightly_recluster_event.apply_async(
                    args=[str(event_id)], queue="cluster", countdown=_RECLUSTER_COUNTDOWN
                )

        return {"photo_id": photo_id, "face_count": len(new_face_ids)}

    except Exception as exc:
        logger.exception("extract_faces_task failed photo=%s", photo_id)
        raise self.retry(exc=exc)


_redis = redis_client.from_url(settings.redis_url)


# ── Task 2: Cluster faces in event and assign to global clusters ──────────────

@celery_app.task(
    name="app.workers.celery_app.cluster_and_assign_task",
    bind=True,
    max_retries=2,
    default_retry_delay=120,
)
def cluster_and_assign_task(self, event_id: str) -> dict:
    """
    1. Load unassigned face embeddings for this event.
    2. DBSCAN within the event → tight temporary groups.
    3. Match each group against all existing global Cluster centroids.
       - Similarity above threshold → existing cluster (same person)
       - Below threshold → new cluster (new person)
    4. Write cluster_id onto each Face row.
    5. Create / update Cluster rows (centroid, face_count, event_count).
    """
    try:
        with get_sync_session() as db:
            rows = db.execute(
                select(
                    Face.id, Face.embedding, Face.detection_score,
                    Face.is_low_quality, Face.blur_score, Face.brightness,
                    Face.pose_yaw,
                )
                .where(Face.event_id == uuid.UUID(event_id))
                .where(Face.cluster_id.is_(None))
                .where(Face.detection_score >= settings.face_detection_min_score)
                # LQ faces always pass blur/brightness so Stage 3/4 can assign them.
                # NULL = extracted before these columns existed → include (backward compat).
                .where(
                    Face.is_low_quality |
                    (Face.blur_score.is_(None)) |
                    (Face.blur_score >= settings.face_min_blur_score)
                )
                .where(
                    Face.is_low_quality |
                    (Face.brightness.is_(None)) |
                    (Face.brightness >= settings.face_min_brightness)
                )
            ).all()

            if not rows:
                logger.info("No unassigned faces for event %s", event_id)
                return {"event_id": event_id, "assigned": 0}

            # Split into high-quality (used for clustering + centroid) and
            # low-quality (assigned to nearest cluster only, never create/update).
            # Re-evaluate using stored blur_score/brightness against current thresholds
            # so config changes take effect without re-extraction.
            # Absolute junk floors — skip entirely, never form any cluster.
            # Values below these are pitch-black or near-uniform (lights, dark blobs).
            _JUNK_MIN_BRIGHTNESS = 15.0
            _JUNK_MIN_BLUR       = 5.0

            hq_records = []
            lq_records = []
            for r in rows:
                # Hard skip absolute junk regardless of is_low_quality flag
                if (r.brightness is not None and r.brightness < _JUNK_MIN_BRIGHTNESS) or \
                   (r.blur_score  is not None and r.blur_score  < _JUNK_MIN_BLUR):
                    continue

                rec = FaceRecord(
                    face_id=str(r.id),
                    embedding=np.array(r.embedding, dtype=np.float32),
                    detection_score=float(r.detection_score),
                    blur_score=float(r.blur_score) if r.blur_score is not None else 0.0,
                    pose_yaw=float(r.pose_yaw) if r.pose_yaw is not None else None,
                )
                is_lq = (
                    r.is_low_quality
                    or (r.blur_score is not None
                        and r.blur_score < settings.face_min_blur_score)
                    or (r.brightness is not None
                        and r.brightness < settings.face_min_brightness)
                )
                if is_lq:
                    lq_records.append(rec)
                else:
                    hq_records.append(rec)

            # new_cluster_ids is derived after assign_within_event_clusters below —
            # no full Cluster table scan needed (Fix 5).

            # ── Stage 1 & 2: HQ faces only → DBSCAN → pgvector cluster match ──
            assignments, updates = [], []
            within_event_groups = []
            if hq_records:
                within_event_groups = group_faces_within_event(hq_records)
                assignments, updates = assign_within_event_clusters(
                    within_event_groups, db
                )

            # ── Stage 3: LQ faces → assign to nearest cluster only ───────────
            # Never update a centroid for a blurry face; create new cluster only
            # as a last resort in Stage 4 below.
            #
            # KEY: new HQ clusters from Stage 1/2 are not in pgvector yet (uncommitted).
            # Check them in-memory first so an LQ face of the same person doesn't
            # miss its HQ cluster and create a duplicate in Stage 4.
            backend = get_vector_backend()
            threshold = 1.0 - settings.cluster_merge_threshold

            # Derive new HQ cluster IDs from the is_new_cluster flag — no DB scan needed
            new_hq_cluster_ids = {a.cluster_id for a in assignments if a.is_new_cluster}
            new_hq_centroids: dict[str, np.ndarray] = {
                upd.cluster_id: upd.new_centroid
                for upd in updates
                if upd.cluster_id in new_hq_cluster_ids
            }

            lq_assignments: list[tuple[str, str]] = []
            lq_matched_ids: set[str] = set()

            # Stage 3 Step A: batch check against new HQ clusters created this run
            # (not yet in pgvector). Build the centroid matrix ONCE and do a single
            # (L, 512) @ (512, C) matmul for all LQ faces instead of rebuilding per face.
            if new_hq_centroids and lq_records:
                hq_ids  = list(new_hq_centroids.keys())
                hq_mat  = np.vstack(list(new_hq_centroids.values()))   # (C, 512) — built once
                lq_embs = np.vstack([r.embedding for r in lq_records]) # (L, 512)
                all_sims = lq_embs @ hq_mat.T                           # (L, C) — one BLAS call
                best_col = np.argmax(all_sims, axis=1)                   # (L,)
                best_sim = all_sims[np.arange(len(lq_records)), best_col]

                for rec, col, sim in zip(lq_records, best_col, best_sim):
                    if float(sim) >= threshold:
                        lq_assignments.append((rec.face_id, hq_ids[int(col)]))
                        lq_matched_ids.add(rec.face_id)

            # Stage 3 Step B: batch pgvector search for still-unmatched LQ faces
            # (clusters from previous events). One round-trip per 200 faces instead of one per face.
            unmatched_lq = [r for r in lq_records if r.face_id not in lq_matched_ids]
            if unmatched_lq:
                unmatched_embs = np.vstack([r.embedding for r in unmatched_lq])  # (U, 512)
                batch_results = backend.search_clusters_batch(
                    db, unmatched_embs, k=settings.cluster_centroid_k, min_similarity=threshold
                )
                for rec, results in zip(unmatched_lq, batch_results):
                    if results:
                        lq_assignments.append((rec.face_id, str(results[0][0])))
                        lq_matched_ids.add(rec.face_id)

            # ── Stage 4: Unmatched LQ faces → cluster and create new groups ──
            # Handles people who only appear in blurry/angled shots in this event.
            # We create new clusters for them but never update existing centroids
            # with LQ embeddings.
            # Only high-confidence LQ faces are eligible for Stage 4 cluster creation.
            # Background runners in dim/blurry conditions score 0.70–0.74;
            # clearly visible people score 0.75+.
            _STAGE4_MIN_SCORE = 0.75
            lq_unmatched = [
                rec for rec in lq_records
                if rec.face_id not in lq_matched_ids
                and rec.detection_score >= _STAGE4_MIN_SCORE
            ]
            lq_within_groups, lq_new_assignments, lq_new_updates = [], [], []
            if lq_unmatched:
                logger.info(
                    "Stage 4: %d unmatched LQ faces pass score gate (min=%.2f)",
                    len(lq_unmatched), _STAGE4_MIN_SCORE,
                )
                lq_within_groups = group_faces_within_event(lq_unmatched)
                lq_new_assignments, lq_new_updates = assign_within_event_clusters(lq_within_groups, db)
                # Only create new clusters from LQ — skip existing-cluster updates.
                # Use is_new_cluster flag — no DB scan needed.
                lq_new_cluster_ids_from_stage4 = {a.cluster_id for a in lq_new_assignments if a.is_new_cluster}
                lq_new_updates = [
                    u for u in lq_new_updates
                    if u.cluster_id in lq_new_cluster_ids_from_stage4
                ]
                lq_new_assignments = [
                    a for a in lq_new_assignments
                    if a.cluster_id in lq_new_cluster_ids_from_stage4
                ]

        # ── Compute which clusters are brand-new (not yet in DB) ─────────────
        # Derived from is_new_cluster flag — no full Cluster table scan needed.
        new_cluster_ids = (
            {a.cluster_id for a in assignments if a.is_new_cluster}
            | {u.cluster_id for u in lq_new_updates}
        )

        # Best representative face per new cluster (HQ preferred; LQ as fallback)
        best_face_per_cluster: dict[str, tuple[str, float]] = {}
        for wg in within_event_groups:
            if wg.face_ids:
                assign = next((a for a in assignments if a.face_id == wg.face_ids[0]), None)
                if assign:
                    cid = assign.cluster_id
                    if cid in new_cluster_ids:
                        prev = best_face_per_cluster.get(cid)
                        if prev is None or wg.best_score > prev[1]:
                            best_face_per_cluster[cid] = (wg.best_face_id, wg.best_score)
        for wg in lq_within_groups:
            if wg.face_ids:
                assign = next((a for a in lq_new_assignments if a.face_id == wg.face_ids[0]), None)
                if assign:
                    cid = assign.cluster_id
                    if cid in new_cluster_ids and cid not in best_face_per_cluster:
                        best_face_per_cluster[cid] = (wg.best_face_id, wg.best_score)

        logger.info(
            "cluster_and_assign: event=%s  hq=%d  lq=%d  lq_assigned=%d  lq_new_clusters=%d",
            event_id, len(hq_records), len(lq_records), len(lq_assignments), len(lq_new_updates),
        )

        with get_sync_session() as db:
            # ── Create new HQ Cluster rows FIRST (FK must exist before faces reference them) ──
            # new_cluster_ids already computed above from is_new_cluster flag (no DB scan).
            hq_new_cluster_ids = new_cluster_ids - {u.cluster_id for u in lq_new_updates}
            for cluster_id in hq_new_cluster_ids:
                upd = next(u for u in updates if u.cluster_id == cluster_id)
                db.add(Cluster(
                    id=uuid.UUID(cluster_id),
                    centroid=upd.new_centroid.tolist(),
                    face_count=upd.new_face_count,
                    event_count=1,
                    representative_s3_key=None,  # filled by avatar upload below
                ))

            # ── Batch update existing Cluster rows (Fix 6) ───────────────────
            # Step 1: fetch all existing clusters needing update in ONE query
            existing_ids_to_update = [
                uuid.UUID(upd.cluster_id) for upd in updates
                if upd.cluster_id not in new_cluster_ids
            ]
            if existing_ids_to_update:
                existing_rows = {
                    str(r.id): r
                    for r in db.execute(
                        select(Cluster).where(Cluster.id.in_(existing_ids_to_update))
                    ).scalars().all()
                }
                # Step 2: event-seen counts in ONE query
                event_seen = {
                    str(row.cluster_id): row.cnt
                    for row in db.execute(
                        text(
                            "SELECT cluster_id, COUNT(*) AS cnt FROM faces "
                            "WHERE cluster_id = ANY(:ids) AND event_id = :eid GROUP BY cluster_id"
                        ),
                        {"ids": existing_ids_to_update, "eid": uuid.UUID(event_id)},
                    ).fetchall()
                }
                # Step 3: compute EMA centroids in Python, bulk UPDATE chunked at 500 rows
                _CHUNK = 500
                centroid_updates: list[tuple[str, list, int, int]] = []
                for upd in updates:
                    if upd.cluster_id in new_cluster_ids:
                        continue
                    row = existing_rows.get(upd.cluster_id)
                    if not row:
                        continue
                    new_centroid = ema_centroid(
                        np.array(row.centroid, dtype=np.float32),
                        upd.new_centroid,
                        alpha=settings.centroid_ema_alpha,
                    )
                    event_inc = 1 if event_seen.get(upd.cluster_id, 0) == 0 else 0
                    centroid_updates.append((
                        upd.cluster_id,
                        new_centroid.tolist(),
                        upd.new_face_count,
                        event_inc,
                    ))
                for chunk in _chunks(centroid_updates, _CHUNK):
                    values_sql = ", ".join(
                        f"('{cid}'::uuid, ARRAY{centroid}::vector, {fc}, {ei})"
                        for cid, centroid, fc, ei in chunk
                    )
                    db.execute(text(f"""
                        UPDATE clusters SET
                          centroid    = v.centroid,
                          face_count  = clusters.face_count + v.face_count,
                          event_count = clusters.event_count + v.event_inc,
                          updated_at  = NOW()
                        FROM (VALUES {values_sql}) AS v(id, centroid, face_count, event_inc)
                        WHERE clusters.id = v.id
                    """))

            # Flush so all Cluster rows exist before face FK assignments and anchor inserts
            db.flush()

            # ── Batch anchor upserts (Fix 7) ──────────────────────────────────
            # Replaces per-call upsert_cluster_anchor loop (was 6K DB calls for 3K anchors).
            if within_event_groups:
                face_id_to_row = {str(r.id): r for r in rows}
                face_id_to_emb = {
                    str(r.id): np.array(r.embedding, dtype=np.float32) for r in rows
                }
                assign_map = {a.face_id: a.cluster_id for a in assignments}

                anchor_rows = []
                for wg in within_event_groups:
                    cluster_id = assign_map.get(wg.best_face_id)
                    if not cluster_id:
                        continue
                    pose_map = {
                        "frontal":       (wg.best_frontal_emb, wg.pose_quality.get("frontal",       0.0)),
                        "left_profile":  (wg.best_left_emb,    wg.pose_quality.get("left_profile",  0.0)),
                        "right_profile": (wg.best_right_emb,   wg.pose_quality.get("right_profile", 0.0)),
                    }
                    for pose_type, (emb, quality) in pose_map.items():
                        if emb is None or quality == 0.0:
                            continue
                        anchor_rows.append({
                            "id": str(uuid.uuid4()),
                            "cluster_id": cluster_id,
                            "pose_type": pose_type,
                            "embedding": emb.tolist(),
                            "quality_score": float(quality),
                        })

                _ANCHOR_CHUNK = 500
                for chunk in _chunks(anchor_rows, _ANCHOR_CHUNK):
                    parts = []
                    for r in chunk:
                        rid, cid, pt, emb, qs = r["id"], r["cluster_id"], r["pose_type"], r["embedding"], r["quality_score"]
                        parts.append(f"('{rid}'::uuid, '{cid}'::uuid, '{pt}', ARRAY{emb}::vector, {qs}, 1)")
                    values_sql = ", ".join(parts)
                    db.execute(text(f"""
                        INSERT INTO cluster_anchors (id, cluster_id, pose_type, embedding, quality_score, face_count)
                        VALUES {values_sql}
                        ON CONFLICT (cluster_id, pose_type) DO UPDATE SET
                          embedding     = CASE WHEN EXCLUDED.quality_score > cluster_anchors.quality_score
                                               THEN EXCLUDED.embedding
                                               ELSE cluster_anchors.embedding END,
                          quality_score = GREATEST(EXCLUDED.quality_score, cluster_anchors.quality_score),
                          face_count    = cluster_anchors.face_count + 1,
                          updated_at    = NOW()
                    """))

            # ── Local merge check (unchanged — runs only for high-quality faces) ──
            _LOCAL_REFINE_MIN_SCORE = 0.80
            _LOCAL_REFINE_MIN_BLUR  = 60.0
            _LOCAL_REFINE_MIN_SIM   = 0.60
            if within_event_groups:
                for a in assignments:
                    r = face_id_to_row.get(a.face_id)
                    if r is None:
                        continue
                    if (float(r.detection_score) >= _LOCAL_REFINE_MIN_SCORE
                            and float(r.blur_score or 0) >= _LOCAL_REFINE_MIN_BLUR):
                        _local_merge_check(
                            db, a.cluster_id,
                            face_id_to_emb[a.face_id],
                            _LOCAL_REFINE_MIN_SIM,
                        )

            # ── Create Stage 4 new clusters (LQ-only groups) ─────────────────
            for upd in lq_new_updates:
                db.add(Cluster(
                    id=uuid.UUID(upd.cluster_id),
                    centroid=upd.new_centroid.tolist(),
                    face_count=upd.new_face_count,
                    event_count=1,
                    representative_s3_key=None,  # no avatar for LQ-only clusters
                ))

            db.flush()

            # ── Batch all face assignments (Fix 8) ────────────────────────────
            # Combine HQ + LQ existing + LQ new into one VALUES UPDATE, chunked at 500.
            all_face_assignments = (
                [(a.face_id, a.cluster_id) for a in assignments]
                + list(lq_assignments)
                + [(a.face_id, a.cluster_id) for a in lq_new_assignments]
            )
            _FACE_CHUNK = 500
            for chunk in _chunks(all_face_assignments, _FACE_CHUNK):
                values_sql = ", ".join(
                    f"('{face_id}'::uuid, '{cluster_id}'::uuid)"
                    for face_id, cluster_id in chunk
                )
                db.execute(text(f"""
                    UPDATE faces SET cluster_id = v.cid
                    FROM (VALUES {values_sql}) AS v(fid, cid)
                    WHERE faces.id = v.fid
                """))

            db.commit()

        # ── Upload cluster avatars in parallel (Fix 1) ───────────────────────
        # One S3 upload per NEW cluster only (not per face). Runs after commit so
        # face/photo rows are visible. Each thread opens its own session.
        if best_face_per_cluster:
            avatar_keys: dict[str, str] = {}
            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = {
                    executor.submit(_upload_cluster_avatar, cid, fid_score[0]): cid
                    for cid, fid_score in best_face_per_cluster.items()
                    if fid_score[0] is not None
                }
                for future in as_completed(futures):
                    cid = futures[future]
                    try:
                        key = future.result()
                        if key:
                            avatar_keys[cid] = key
                    except Exception:
                        logger.exception("Avatar upload failed for cluster %s", cid)

            if avatar_keys:
                with get_sync_session() as db:
                    for cid, key in avatar_keys.items():
                        db.execute(
                            text("UPDATE clusters SET representative_s3_key = :key WHERE id = :id"),
                            {"key": key, "id": uuid.UUID(cid)},
                        )
                    db.commit()

        total_assigned = len(assignments) + len(lq_assignments) + len(lq_new_assignments)
        return {
            "event_id": event_id,
            "assigned": total_assigned,
            "hq_assigned": len(assignments),
            "lq_assigned": len(lq_assignments),
            "lq_new_clusters": len(lq_new_updates),
            "new_clusters": len(new_cluster_ids),
            "matched_clusters": len(updates) - (len(new_cluster_ids) - len(lq_new_updates)),
        }

    except Exception as exc:
        logger.exception("cluster_and_assign_task failed event=%s", event_id)
        raise self.retry(exc=exc)


# ── Task 3: Nightly all-events dispatcher ─────────────────────────────────────

@celery_app.task(
    name="app.workers.celery_app.nightly_recluster_all",
    bind=True,
    max_retries=1,
)
def nightly_recluster_all(self) -> dict:
    """
    Triggered by Celery beat at 02:00 UTC.
    Dispatches nightly_recluster_event ONLY for events with recent photo activity
    (last recluster_lookback_days days). Stale events are skipped entirely —
    this keeps nightly cost proportional to upload activity, not total event count.
    """
    try:
        from datetime import datetime, timedelta
        cutoff = datetime.utcnow() - timedelta(days=settings.recluster_lookback_days)
        with get_sync_session() as db:
            event_ids = [
                str(r.event_id)
                for r in db.execute(
                    select(Photo.event_id)
                    .where(Photo.created_at >= cutoff)
                    .distinct()
                ).all()
            ]
        for eid in event_ids:
            nightly_recluster_event.apply_async(args=[eid], queue="cluster")
        logger.info(
            "nightly_recluster_all: dispatched %d active events (lookback=%dd)",
            len(event_ids), settings.recluster_lookback_days,
        )
        return {"dispatched": len(event_ids)}
    except Exception as exc:
        logger.exception("nightly_recluster_all failed")
        raise self.retry(exc=exc)


# ── Task 4: Nightly offline re-clustering for one event ───────────────────────

@celery_app.task(
    name="app.workers.celery_app.nightly_recluster_event",
    bind=True,
    max_retries=1,
    default_retry_delay=300,
)
def nightly_recluster_event(self, event_id: str) -> dict:
    """
    Offline drift correction for a single event — dispatched by nightly_recluster_all.

    Re-runs DBSCAN on all HQ faces in the event. When DBSCAN groups faces that
    currently belong to different clusters, the majority cluster wins and minority
    faces are reassigned. This corrects wrong splits caused by online clustering noise
    (pose variation, occlusion, ordering effects).

    A safety guard (cluster_max_radius) prevents runaway identity collapse.
    """
    try:
        with get_sync_session() as db:
            # Step 1: Compact soft merges older than 1 hour into face rows
            compacted = _compact_soft_merges(db, event_id)
            if compacted:
                db.commit()

            rows = db.execute(
                select(
                    Face.id, Face.embedding, Face.cluster_id,
                    Face.detection_score, Face.blur_score, Face.pose_yaw,
                )
                .where(Face.event_id == uuid.UUID(event_id))
                .where(Face.is_low_quality == False)
                .where(Face.cluster_id.isnot(None))
                .where(Face.detection_score >= settings.face_detection_min_score)
            ).all()

            if len(rows) < 2:
                return {"event_id": event_id, "corrected": 0, "compacted": compacted}

            face_records = [
                FaceRecord(
                    face_id=str(r.id),
                    embedding=np.array(r.embedding, dtype=np.float32),
                    detection_score=float(r.detection_score),
                    blur_score=float(r.blur_score) if r.blur_score is not None else 0.0,
                    pose_yaw=float(r.pose_yaw) if r.pose_yaw is not None else None,
                )
                for r in rows
            ]
            old_cluster_ids = {str(r.id): str(r.cluster_id) for r in rows}

            # Re-run within-event DBSCAN using current settings
            new_groups = group_faces_within_event(face_records)

            corrections = 0
            for group in new_groups:
                if len(group.face_ids) < 2:
                    continue

                # Count votes: which existing cluster do most faces in this group belong to?
                votes: dict[str, int] = {}
                for fid in group.face_ids:
                    cid = old_cluster_ids.get(fid)
                    if cid:
                        votes[cid] = votes.get(cid, 0) + 1

                if len(votes) <= 1:
                    continue  # all faces already agree — no correction needed

                majority_cid = max(votes, key=lambda c: votes[c])
                minority_face_ids = [
                    fid for fid in group.face_ids
                    if old_cluster_ids.get(fid) != majority_cid
                ]
                if not minority_face_ids:
                    continue

                # Safety guard: reject if the group centroid is too far from the majority cluster
                if not _cluster_safe_to_merge(
                    db, majority_cid, group.centroid, settings.cluster_max_radius
                ):
                    logger.warning(
                        "nightly_recluster: safety guard rejected merge into %s (event=%s)",
                        majority_cid, event_id,
                    )
                    continue

                db.execute(
                    Face.__table__.update()
                    .where(Face.id.in_([uuid.UUID(fid) for fid in minority_face_ids]))
                    .values(cluster_id=uuid.UUID(majority_cid))
                )
                corrections += len(minority_face_ids)
                logger.info(
                    "nightly_recluster: reassigned %d faces → cluster %s (event=%s)",
                    len(minority_face_ids), majority_cid, event_id,
                )

            if corrections:
                db.commit()

        return {"event_id": event_id, "compacted": compacted, "corrected": corrections}

    except Exception as exc:
        logger.exception("nightly_recluster_event failed event=%s", event_id)
        raise self.retry(exc=exc)
