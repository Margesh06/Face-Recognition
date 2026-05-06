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
from typing import Optional

import numpy as np
from celery import Celery
from sqlalchemy import select, func

from app.config import get_settings
from app.core.clustering import (
    FaceRecord,
    assign_within_event_clusters,
    group_faces_within_event,
    weighted_centroid,
)
from app.core.face_extractor import extract_faces
from app.core.vector_search import get_vector_backend
from app.db import get_sync_session
from app.models import Cluster, Face, Photo
from app.storage.s3 import download_bytes, upload_bytes

logger = logging.getLogger(__name__)
settings = get_settings()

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
        "app.workers.celery_app.extract_faces_task":       {"queue": "extract"},
        "app.workers.celery_app.cluster_and_assign_task":  {"queue": "cluster"},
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
                face_s3_key = f"faces/{event_id}/{face_id}.jpg"
                upload_bytes(det.face_crop_bytes, face_s3_key, "image/jpeg")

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
                )
                db.add(face)
                new_face_ids.append((face_id, det.embedding))

            photo.status = "done"
            photo.face_count = len(result.faces)
            photo.width = result.image_width
            photo.height = result.image_height
            db.commit()

        # Check if this was the last pending photo in the event
        _maybe_trigger_clustering(str(event_id))

        return {"photo_id": photo_id, "face_count": len(new_face_ids)}

    except Exception as exc:
        logger.exception("extract_faces_task failed photo=%s", photo_id)
        raise self.retry(exc=exc)


def _maybe_trigger_clustering(event_id: str) -> None:
    with get_sync_session() as db:
        pending = db.scalar(
            select(func.count(Photo.id))
            .where(Photo.event_id == uuid.UUID(event_id))
            .where(Photo.status.in_(["pending", "processing"]))
        )
    if pending == 0:
        logger.info("All photos done for event %s — triggering clustering", event_id)
        cluster_and_assign_task.apply_async(args=[event_id], queue="cluster")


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

            existing_cluster_ids = {
                str(r.id)
                for r in db.execute(select(Cluster.id)).all()
            }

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

            new_hq_centroids: dict[str, np.ndarray] = {
                upd.cluster_id: upd.new_centroid
                for upd in updates
                if upd.cluster_id not in existing_cluster_ids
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
                    db, unmatched_embs, k=1, min_similarity=threshold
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
                # Only create new clusters from LQ — skip existing-cluster updates
                lq_new_updates = [
                    u for u in lq_new_updates
                    if u.cluster_id not in existing_cluster_ids
                ]
                lq_new_cluster_ids_from_stage4 = {u.cluster_id for u in lq_new_updates}
                lq_new_assignments = [
                    a for a in lq_new_assignments
                    if a.cluster_id in lq_new_cluster_ids_from_stage4
                ]

        # ── Compute which clusters are brand-new (not yet in DB) ─────────────
        new_cluster_ids = {
            upd.cluster_id for upd in updates
            if upd.cluster_id not in existing_cluster_ids
        } | {u.cluster_id for u in lq_new_updates}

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
            # Create new HQ Cluster rows FIRST (FK must exist before faces reference it)
            hq_new_cluster_ids = {
                upd.cluster_id for upd in updates
                if upd.cluster_id not in existing_cluster_ids
            }
            for cluster_id in hq_new_cluster_ids:
                upd = next(u for u in updates if u.cluster_id == cluster_id)
                best_face_id = best_face_per_cluster.get(cluster_id, (None, 0))[0]
                rep_key = f"faces/{event_id}/{best_face_id}.jpg" if best_face_id else None

                db.add(Cluster(
                    id=uuid.UUID(cluster_id),
                    centroid=upd.new_centroid.tolist(),
                    face_count=upd.new_face_count,
                    event_count=1,
                    representative_s3_key=rep_key,
                ))

            # Update existing Cluster rows (weighted centroid + counts) — HQ only
            for upd in updates:
                if upd.cluster_id in existing_cluster_ids:
                    existing = db.get(Cluster, uuid.UUID(upd.cluster_id))
                    if existing:
                        existing.centroid = weighted_centroid(
                            np.array(existing.centroid, dtype=np.float32),
                            existing.face_count,
                            upd.new_centroid,
                            upd.new_face_count,
                        ).tolist()
                        existing.face_count += upd.new_face_count
                        seen_in_event = db.scalar(
                            select(func.count(Face.id))
                            .where(Face.cluster_id == uuid.UUID(upd.cluster_id))
                            .where(Face.event_id == uuid.UUID(event_id))
                        )
                        if seen_in_event == upd.new_face_count:
                            existing.event_count += 1

            # Flush so all Cluster rows exist before face FK assignments
            db.flush()

            # Assign HQ faces
            cluster_to_hq_faces: dict[str, list[str]] = {}
            for a in assignments:
                cluster_to_hq_faces.setdefault(a.cluster_id, []).append(a.face_id)
            for cluster_id, face_ids in cluster_to_hq_faces.items():
                db.execute(
                    Face.__table__.update()
                    .where(Face.id.in_([uuid.UUID(fid) for fid in face_ids]))
                    .values(cluster_id=uuid.UUID(cluster_id))
                )

            # Assign LQ faces matched to existing clusters (no centroid update)
            for face_id, cluster_id in lq_assignments:
                db.execute(
                    Face.__table__.update()
                    .where(Face.id == uuid.UUID(face_id))
                    .values(cluster_id=uuid.UUID(cluster_id))
                )

            # Create Stage 4 new clusters (LQ-only groups, no existing cluster matched)
            for upd in lq_new_updates:
                best_face_id = best_face_per_cluster.get(upd.cluster_id, (None, 0))[0]
                rep_key = f"faces/{event_id}/{best_face_id}.jpg" if best_face_id else None
                db.add(Cluster(
                    id=uuid.UUID(upd.cluster_id),
                    centroid=upd.new_centroid.tolist(),
                    face_count=upd.new_face_count,
                    event_count=1,
                    representative_s3_key=rep_key,
                ))

            db.flush()

            # Assign Stage 4 LQ faces to their new clusters
            cluster_to_lq_new_faces: dict[str, list[str]] = {}
            for a in lq_new_assignments:
                cluster_to_lq_new_faces.setdefault(a.cluster_id, []).append(a.face_id)
            for cluster_id, face_ids in cluster_to_lq_new_faces.items():
                db.execute(
                    Face.__table__.update()
                    .where(Face.id.in_([uuid.UUID(fid) for fid in face_ids]))
                    .values(cluster_id=uuid.UUID(cluster_id))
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
