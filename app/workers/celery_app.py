"""
Celery tasks — simplified pipeline.

Flow for a new event upload:
  1. extract_faces_task (per photo)      → detect faces, store embeddings
  2. cluster_and_assign_task (per event) → DBSCAN within event, assign to
                                           global clusters, write cluster_id
                                           on each Face row

That's it. The cluster_id IS the person. No separate merge step.
"""

from __future__ import annotations

import logging
import uuid

import numpy as np
from celery import Celery
from celery.schedules import crontab
from sqlalchemy import select, func, update

from app.config import get_settings
from app.core.clustering import (
    FaceRecord,
    GlobalClusterMatcher,
    WithinEventCluster,
    assign_within_event_clusters,
    group_faces_within_event,
    weighted_centroid,
)
from app.core.face_extractor import extract_faces
from app.core.faiss_index import get_index_manager
from app.db import get_sync_session
from app.models import Cluster, Event, Face, Photo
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
        "app.workers.celery_app.rebuild_faiss_task":       {"queue": "cluster"},
    },
    beat_schedule={
        "nightly-faiss-rebuild": {
            "task": "app.workers.celery_app.rebuild_faiss_task",
            "schedule": crontab(hour=3, minute=0),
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

        # Add embeddings to FAISS for future ANN lookups
        if new_face_ids:
            embs = np.vstack([e for _, e in new_face_ids]).astype(np.float32)
            get_index_manager().add(embs, [fid for fid, _ in new_face_ids])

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
                select(Face.id, Face.embedding, Face.detection_score, Face.is_low_quality)
                .where(Face.event_id == uuid.UUID(event_id))
                .where(Face.cluster_id.is_(None))
            ).all()

            if not rows:
                logger.info("No unassigned faces for event %s", event_id)
                return {"event_id": event_id, "assigned": 0}

            # Split into high-quality (used for clustering + centroid) and
            # low-quality (assigned to nearest cluster only, never create/update)
            hq_records = []
            lq_records = []
            for r in rows:
                rec = FaceRecord(
                    face_id=str(r.id),
                    embedding=np.array(r.embedding, dtype=np.float32),
                    detection_score=float(r.detection_score),
                )
                if r.is_low_quality:
                    lq_records.append(rec)
                else:
                    hq_records.append(rec)

            # Load all existing cluster centroids into matcher
            cluster_rows = db.execute(
                select(Cluster.id, Cluster.centroid, Cluster.face_count)
            ).all()

        matcher = GlobalClusterMatcher()
        matcher.load([
            (str(r.id), np.array(r.centroid, dtype=np.float32))
            for r in cluster_rows
            if r.centroid is not None
        ])

        # ── Stage 1 & 2: HQ faces only → DBSCAN → global cluster assignment ──
        assignments, updates = [], []
        if hq_records:
            within_event_groups = group_faces_within_event(hq_records)
            assignments, updates = assign_within_event_clusters(within_event_groups, matcher)
        else:
            within_event_groups = []

        existing_cluster_ids = {str(r.id) for r in cluster_rows}
        new_cluster_ids = {
            upd.cluster_id for upd in updates
            if upd.cluster_id not in existing_cluster_ids
        }

        # Find best representative face per new cluster (HQ only)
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

        # ── Stage 3: LQ faces → assign to nearest existing cluster only ───────
        # Never create a new cluster or update a centroid for a blurry face.
        lq_assignments: list[tuple[str, str]] = []  # (face_id, cluster_id)
        for rec in lq_records:
            match = matcher.find_nearest(rec.embedding)
            if match:
                lq_assignments.append((rec.face_id, match[0]))
            # If no match at all → leave cluster_id NULL (orphan LQ face)

        logger.info(
            "cluster_and_assign: event=%s  hq=%d  lq=%d  lq_assigned=%d",
            event_id, len(hq_records), len(lq_records), len(lq_assignments),
        )

        with get_sync_session() as db:
            # Create new Cluster rows FIRST (FK must exist before faces reference it)
            for cluster_id in new_cluster_ids:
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

            # Assign LQ faces (no centroid update)
            for face_id, cluster_id in lq_assignments:
                db.execute(
                    Face.__table__.update()
                    .where(Face.id == uuid.UUID(face_id))
                    .values(cluster_id=uuid.UUID(cluster_id))
                )

            db.commit()

        total_assigned = len(assignments) + len(lq_assignments)
        return {
            "event_id": event_id,
            "assigned": total_assigned,
            "hq_assigned": len(assignments),
            "lq_assigned": len(lq_assignments),
            "new_clusters": len(new_cluster_ids),
            "matched_clusters": len(updates) - len(new_cluster_ids),
        }

    except Exception as exc:
        logger.exception("cluster_and_assign_task failed event=%s", event_id)
        raise self.retry(exc=exc)


# ── Task 3: Nightly FAISS rebuild ─────────────────────────────────────────────

@celery_app.task(name="app.workers.celery_app.rebuild_faiss_task")
def rebuild_faiss_task() -> dict:
    logger.info("Starting nightly FAISS rebuild...")
    with get_sync_session() as db:
        rows = db.execute(select(Face.id, Face.embedding)).all()

    if not rows:
        return {"rebuilt": False}

    face_ids = [str(r.id) for r in rows]
    embeddings = np.vstack([np.array(r.embedding, dtype=np.float32) for r in rows])
    get_index_manager().force_rebuild(embeddings, face_ids)
    return {"rebuilt": True, "face_count": len(face_ids)}
