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
from app.core.face_extractor import extract_faces, extract_faces_batch_optimized
from app.core.vector_search import get_vector_backend
from app.db import get_sync_session
from app.models import Cluster, Face, Photo
from app.storage.s3 import copy_object, delete_event_temp_crops, download_bytes, upload_bytes

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Shared helpers ────────────────────────────────────────────────────────────

def _make_thumbnail(image_bytes: bytes) -> Optional[bytes]:
    """
    Resize image to fit within (thumb_width × thumb_height) preserving aspect ratio.
    Returns JPEG bytes, or None on failure.
    """
    try:
        import cv2
        import numpy as np
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        tw, th = settings.thumb_width, settings.thumb_height
        scale = min(tw / w, th / h)
        if scale < 1.0:                         # only downscale, never upscale
            img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return bytes(buf)
    except Exception as exc:
        logger.warning("Thumbnail generation failed: %s", exc)
        return None


def _chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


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
        "app.workers.celery_app.extract_faces_task":                 {"queue": "extract"},
        "app.workers.celery_app.extract_faces_batch_task":           {"queue": "extract"},
        "app.workers.celery_app.cluster_and_assign_task":            {"queue": "cluster"},
        "app.workers.celery_app.nightly_recluster_all":              {"queue": "cluster"},
        "app.workers.celery_app.nightly_recluster_event":            {"queue": "cluster"},
        "app.workers.celery_app.check_and_trigger_final_cluster":    {"queue": "cluster"},
        "app.workers.celery_app.cleanup_event_redis_keys":           {"queue": "cluster"},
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
            # Idempotency guard: skip photos already fully processed so a Celery
            # retry after a post-commit crash doesn't re-extract and duplicate faces.
            if photo.status == "done":
                return {"photo_id": photo_id, "face_count": photo.face_count, "skipped": "already_done"}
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

            # Delete any stale face rows before inserting so that a Celery retry
            # (task redelivered after a post-commit crash) never creates duplicates.
            db.execute(
                text("DELETE FROM faces WHERE photo_id = :pid"),
                {"pid": photo.id},
            )

            # Collect face_ids + crop bytes so we can upload temp crops after session closes
            face_crop_uploads: list[tuple[str, bytes]] = []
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
                if det.face_crop_bytes:
                    face_crop_uploads.append((face_id, det.face_crop_bytes))

            thumb_key: Optional[str] = None
            thumb_bytes = _make_thumbnail(image_bytes)
            if thumb_bytes:
                thumb_key = f"thumbnails/{photo_id}.jpg"

            photo.status = "done"
            photo.face_count = len(result.faces)
            photo.width = result.image_width
            photo.height = result.image_height
            if thumb_key:
                photo.s3_thumb_key = thumb_key
            db.commit()

        # Upload face crops + thumbnail outside the DB session.
        for face_id, crop_bytes in face_crop_uploads:
            try:
                upload_bytes(crop_bytes, f"temp-crops/{str(event_id)}/{face_id}.jpg", "image/jpeg")
            except Exception:
                logger.warning("Temp crop upload failed for face %s", face_id)
        if thumb_key and thumb_bytes:
            try:
                upload_bytes(thumb_bytes, thumb_key, "image/jpeg")
            except Exception:
                logger.warning("Thumbnail upload failed for photo %s", photo_id)

        # Step 7: update counters + schedule incremental/final cluster triggers
        _settle    = settings.upload_settle_seconds
        _threshold = settings.incremental_cluster_threshold
        _7DAYS     = 7 * 86400

        # 7a. Increment extracted counter; check threshold boundaries
        new_extracted = _redis.incrby(f"photocluster:extracted:{str(event_id)}", 1)
        _redis.expire(f"photocluster:extracted:{str(event_id)}", _7DAYS)
        prev_extracted = new_extracted - 1

        # 7b. Incremental cluster at each threshold boundary
        if _threshold > 0:
            if (prev_extracted // _threshold) < (new_extracted // _threshold):
                bucket_idx = int(new_extracted // _threshold)
                dedup_key = f"photocluster:cluster_triggered:{str(event_id)}:{bucket_idx}"
                if _redis.set(dedup_key, "1", nx=True, ex=3600):
                    running_key = f"photocluster:cluster_running:{str(event_id)}"
                    if _redis.exists(running_key):
                        logger.info("Incremental cluster #%d skipped — cluster running event=%s", bucket_idx, event_id)
                    else:
                        cluster_and_assign_task.apply_async(args=[str(event_id)], kwargs={"final": False}, queue="cluster")

        # 7c. Backward-compat countdown
        remaining = _redis.decr(f"photo-remaining:{str(event_id)}")

        # 7d. Schedule settling-window final-cluster check (NX = only first task wins)
        check_key = f"photocluster:final_check_scheduled:{str(event_id)}"
        if _redis.set(check_key, "1", nx=True, ex=_settle + 120):
            check_and_trigger_final_cluster.apply_async(
                args=[str(event_id)], queue="cluster", countdown=_settle
            )
            logger.info("Scheduled final-cluster check for event=%s in %ds", event_id, _settle)

        # 7e. Legacy immediate cluster when photo-remaining hits 0
        if remaining == 0:
            logger.info("photo-remaining=0 for event=%s — firing immediate cluster", event_id)
            cluster_and_assign_task.apply_async(args=[str(event_id)], kwargs={"final": False}, queue="cluster")

        return {"photo_id": photo_id, "face_count": len(new_face_ids)}

    except Exception as exc:
        logger.exception("extract_faces_task failed photo=%s", photo_id)
        raise self.retry(exc=exc)


_redis = redis_client.from_url(settings.redis_url)
_RECLUSTER_COUNTDOWN = 600        # seconds — wait for online clustering to finish
_INCREMENTAL_CHECK_BUFFER = 5     # extra seconds buffer when rescheduling check task


def get_dlq(event_id: str) -> dict:
    """Return all failed photo_ids and their errors for an event (ops/debugging)."""
    return _redis.hgetall(f"photocluster:dlq:{event_id}")


# ── Task 1b: Batch face extraction (N photos per task) ───────────────────────

@celery_app.task(
    name="app.workers.celery_app.extract_faces_batch_task",
    bind=True,
    max_retries=3,
    default_retry_delay=60,
    acks_late=True,
)
def extract_faces_batch_task(self, photo_ids: list) -> dict:
    """
    Download N photos → GPU-batched InsightFace → persist all Face rows.

    Improvements over N individual extract_faces_task calls:
      - Fix B: N photos per task → 1/N task overhead (Redis, broker, worker dispatch)
      - Fix C: single ArcFace ONNX call for all faces across N images (8-20x GPU util)
      - Fix A: temp crops uploaded in parallel; single DECRBY(N) to Redis
    """
    n = len(photo_ids)
    try:
        # Step 1: fetch photo metadata + mark as processing in one session
        with get_sync_session() as db:
            rows = db.execute(
                select(Photo.id, Photo.s3_key, Photo.event_id, Photo.status)
                .where(Photo.id.in_([uuid.UUID(pid) for pid in photo_ids]))
            ).all()
            # Skip photos already done — idempotency guard so a Celery retry
            # after a post-commit crash doesn't re-extract and re-insert faces.
            pending_rows = [r for r in rows if r.status != "done"]
            if not pending_rows:
                return {"photo_ids": photo_ids, "total_faces": 0, "batch_size": n, "skipped": "all_done"}
            s3_keys   = {str(r.id): r.s3_key for r in pending_rows}
            event_id  = pending_rows[0].event_id
            photo_ids = [str(r.id) for r in pending_rows]  # narrow to pending only
            db.execute(
                Photo.__table__.update()
                .where(Photo.id.in_([r.id for r in pending_rows]))
                .values(status="processing")
            )
            db.commit()

        # Feature flag: route to AWS Batch GPU inference when enabled
        if settings.batch_enabled:
            from app.batch_submit import submit_batch_extraction
            job_id = submit_batch_extraction(
                photo_ids, str(event_id), job_index=self.request.retries
            )
            return {"photo_ids": photo_ids, "routed_to": "batch", "job_id": job_id}

        # Step 2: parallel S3 downloads
        def _download(pid: str) -> tuple:
            key = s3_keys.get(pid)
            if not key:
                return pid, None
            try:
                return pid, download_bytes(key)
            except Exception as e:
                logger.warning("S3 download failed for %s: %s", pid, e)
                return pid, None

        with ThreadPoolExecutor(max_workers=8) as executor:
            dl_futures = {executor.submit(_download, pid): pid for pid in photo_ids}
            image_data: dict[str, Optional[bytes]] = {}
            for future in as_completed(dl_futures):
                pid, img_bytes = future.result()
                image_data[pid] = img_bytes

        # Step 3: GPU-batched inference
        valid_items = [(pid, image_data[pid]) for pid in photo_ids if image_data.get(pid)]
        failed_ids = [pid for pid in photo_ids if not image_data.get(pid)]

        results_map: dict[str, object] = {}
        if valid_items:
            batch_results = extract_faces_batch_optimized(valid_items)
            for r in batch_results:
                results_map[r.photo_id] = r

        # Step 4: assign face_ids, collect crops + thumbnails for parallel upload
        all_face_rows: list[tuple[str, str, object]] = []  # (photo_id, face_id, det)
        all_crop_uploads: list[tuple[str, bytes]] = []     # (face_id, crop_bytes)
        thumb_uploads: list[tuple[str, str, bytes]] = []   # (photo_id, thumb_key, thumb_bytes)
        photo_stats: dict[str, dict] = {}

        for pid in photo_ids:
            result = results_map.get(pid)
            if not result or result.error:
                photo_stats[pid] = {"status": "failed", "face_count": 0, "width": 0, "height": 0, "thumb_key": None}
                continue
            thumb_key: Optional[str] = None
            raw_bytes = image_data.get(pid)
            if raw_bytes:
                tb = _make_thumbnail(raw_bytes)
                if tb:
                    thumb_key = f"thumbnails/{pid}.jpg"
                    thumb_uploads.append((pid, thumb_key, tb))
            photo_stats[pid] = {
                "status": "done",
                "face_count": len(result.faces),
                "width": result.image_width,
                "height": result.image_height,
                "thumb_key": thumb_key,
            }
            for det in result.faces:
                face_id = str(uuid.uuid4())
                all_face_rows.append((pid, face_id, det))
                if det.face_crop_bytes:
                    all_crop_uploads.append((face_id, det.face_crop_bytes))

        for pid in failed_ids:
            photo_stats[pid] = {"status": "failed", "face_count": 0, "width": 0, "height": 0}

        # Step 5: upload temp crops + thumbnails in parallel (outside DB session)
        def _upload_crop(face_id: str, crop_bytes: bytes) -> None:
            upload_bytes(crop_bytes, f"temp-crops/{str(event_id)}/{face_id}.jpg", "image/jpeg")

        def _upload_thumb(thumb_key: str, tb: bytes) -> None:
            upload_bytes(tb, thumb_key, "image/jpeg")

        s3_uploads = (
            [(fid, cb, "crop") for fid, cb in all_crop_uploads] +
            [(tk, tb, "thumb") for _, tk, tb in thumb_uploads]
        )
        if s3_uploads:
            with ThreadPoolExecutor(max_workers=8) as executor:
                futs = []
                for key, data, kind in s3_uploads:
                    if kind == "crop":
                        futs.append(executor.submit(_upload_crop, key, data))
                    else:
                        futs.append(executor.submit(_upload_thumb, key, data))
                for fut in as_completed(futs):
                    try:
                        fut.result()
                    except Exception:
                        logger.warning("S3 upload failed in batch task")

        # Step 6: bulk INSERT face rows + bulk UPDATE photo rows
        with get_sync_session() as db:
            # Delete any stale face rows first so that a Celery retry (task
            # redelivered after a post-commit crash) never creates duplicates.
            if photo_ids:
                db.execute(
                    text("DELETE FROM faces WHERE photo_id = ANY(:ids)"),
                    {"ids": [uuid.UUID(pid) for pid in photo_ids]},
                )

            for photo_id, face_id, det in all_face_rows:
                db.add(Face(
                    id=uuid.UUID(face_id),
                    photo_id=uuid.UUID(photo_id),
                    event_id=event_id,
                    cluster_id=None,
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
                ))

            for pid, stats in photo_stats.items():
                db.execute(
                    text(
                        "UPDATE photos SET status=:s, face_count=:fc, width=:w, height=:h, "
                        "s3_thumb_key=COALESCE(:tk, s3_thumb_key) WHERE id=:id"
                    ),
                    {
                        "s": stats["status"], "fc": stats["face_count"],
                        "w": stats["width"], "h": stats["height"],
                        "tk": stats["thumb_key"], "id": uuid.UUID(pid),
                    },
                )

            db.commit()

        # Step 7: update counters + incremental/final cluster triggers
        _settle    = settings.upload_settle_seconds
        _threshold = settings.incremental_cluster_threshold
        _7DAYS     = 7 * 86400

        # 7a. Increment extracted counter; detect threshold crossings
        new_extracted = _redis.incrby(f"photocluster:extracted:{str(event_id)}", n)
        _redis.expire(f"photocluster:extracted:{str(event_id)}", _7DAYS)
        prev_extracted = new_extracted - n

        # 7b. Incremental cluster: fire for each threshold boundary crossed
        if _threshold > 0:
            prev_bucket = prev_extracted // _threshold
            new_bucket  = new_extracted  // _threshold
            for bucket_idx in range(int(prev_bucket) + 1, int(new_bucket) + 1):
                dedup_key = f"photocluster:cluster_triggered:{str(event_id)}:{bucket_idx}"
                if _redis.set(dedup_key, "1", nx=True, ex=3600):
                    running_key = f"photocluster:cluster_running:{str(event_id)}"
                    if _redis.exists(running_key):
                        logger.info("Incremental cluster #%d skipped — cluster running event=%s", bucket_idx, event_id)
                    else:
                        logger.info("Incremental cluster #%d event=%s extracted=%d", bucket_idx, event_id, int(new_extracted))
                        cluster_and_assign_task.apply_async(args=[str(event_id)], kwargs={"final": False}, queue="cluster")

        # 7c. Backward-compat countdown DECRBY(N)
        remaining = _redis.decrby(f"photo-remaining:{str(event_id)}", n)

        # 7d. Schedule settling-window final-cluster check (NX = only first batch wins)
        check_key = f"photocluster:final_check_scheduled:{str(event_id)}"
        if _redis.set(check_key, "1", nx=True, ex=_settle + 120):
            check_and_trigger_final_cluster.apply_async(
                args=[str(event_id)], queue="cluster", countdown=_settle
            )
            logger.info("Scheduled final-cluster check for event=%s in %ds", event_id, _settle)

        # 7e. Legacy immediate cluster when photo-remaining hits 0
        if remaining <= 0:
            logger.info("photo-remaining=0 for event=%s — firing immediate cluster", event_id)
            cluster_and_assign_task.apply_async(args=[str(event_id)], kwargs={"final": False}, queue="cluster")

        total_faces = sum(s["face_count"] for s in photo_stats.values())
        return {"photo_ids": photo_ids, "total_faces": total_faces, "batch_size": n}

    except Exception as exc:
        logger.exception("extract_faces_batch_task failed photo_ids=%s", photo_ids)
        raise self.retry(exc=exc)


# ── Task 1c: Check settling window and fire final cluster ─────────────────────

@celery_app.task(
    name="app.workers.celery_app.check_and_trigger_final_cluster",
    bind=True,
    max_retries=10,
    default_retry_delay=60,
)
def check_and_trigger_final_cluster(self, event_id: str) -> dict:
    """
    Runs after upload_settle_seconds of silence. Fires cluster_and_assign_task(final=True)
    once extraction is complete AND no new confirm arrived in the settle window.
    Reschedules itself if the settle window hasn't passed or extraction is still running.
    """
    import time
    _settle    = settings.upload_settle_seconds
    _FINAL_TTL = 86400
    _7DAYS     = 7 * 86400

    try:
        now = int(time.time())

        last_confirm_raw = _redis.get(f"photocluster:last_confirm:{event_id}")
        if last_confirm_raw is None:
            return {"event_id": event_id, "action": "skipped_no_last_confirm"}

        elapsed = now - int(last_confirm_raw)

        # Settle window not passed — reschedule
        if elapsed < _settle:
            wait = (_settle - elapsed) + _INCREMENTAL_CHECK_BUFFER
            logger.info("Final-cluster check deferred event=%s elapsed=%ds wait=%ds", event_id, elapsed, wait)
            _redis.delete(f"photocluster:final_check_scheduled:{event_id}")
            _redis.set(f"photocluster:final_check_scheduled:{event_id}", "1", ex=wait + 60)
            raise self.retry(countdown=wait)

        # Extraction not finished — reschedule
        remaining_raw = _redis.get(f"photo-remaining:{event_id}")
        remaining_count = int(remaining_raw) if remaining_raw is not None else 0
        if remaining_count > 0:
            logger.info("Final-cluster check: %d photos still extracting event=%s", remaining_count, event_id)
            _redis.delete(f"photocluster:final_check_scheduled:{event_id}")
            _redis.set(f"photocluster:final_check_scheduled:{event_id}", "1", ex=_settle + 120)
            raise self.retry(countdown=_settle)

        # Win the NX race → decide cheap vs full recluster based on new photo count
        if _redis.set(f"photocluster:final_cluster_triggered:{event_id}", "1", nx=True, ex=_FINAL_TTL):
            new_photos_raw = _redis.get(f"photocluster:new_photos_since_final:{event_id}")
            new_photos = int(new_photos_raw) if new_photos_raw else 0
            full_threshold = settings.partial_recluster_threshold

            if new_photos < full_threshold:
                logger.info(
                    "Firing incremental merge event=%s new_photos=%d (< threshold %d)",
                    event_id, new_photos, full_threshold,
                )
                cluster_and_assign_task.apply_async(
                    args=[event_id], kwargs={"final": False}, queue="cluster"
                )
            else:
                logger.info(
                    "Firing full final cluster event=%s new_photos=%d (>= threshold %d)",
                    event_id, new_photos, full_threshold,
                )
                cluster_and_assign_task.apply_async(
                    args=[event_id], kwargs={"final": True}, queue="cluster"
                )
            return {
                "event_id": event_id,
                "action": "fired",
                "new_photos": new_photos,
                "full_recluster": new_photos >= full_threshold,
            }

        return {"event_id": event_id, "action": "skipped_duplicate"}

    except self.MaxRetriesExceededError:
        logger.error("check_and_trigger_final_cluster max retries exceeded event=%s", event_id)
        return {"event_id": event_id, "action": "max_retries_exceeded"}
    except Exception as exc:
        logger.exception("check_and_trigger_final_cluster failed event=%s", event_id)
        raise self.retry(exc=exc)


# ── Task 1d: Cleanup transient Redis keys after final cluster ─────────────────

@celery_app.task(
    name="app.workers.celery_app.cleanup_event_redis_keys",
    bind=True,
    max_retries=2,
)
def cleanup_event_redis_keys(self, event_id: str) -> dict:
    """
    Delete all transient Redis keys for an event after final clustering is done.
    Prevents key accumulation across many large events.
    """
    _7DAYS = 7 * 86400
    try:
        keys_to_delete = [
            f"photo-remaining:{event_id}",
            f"photocluster:total_photos:{event_id}",
            f"photocluster:extracted:{event_id}",
            f"photocluster:last_confirm:{event_id}",
            f"photocluster:final_check_scheduled:{event_id}",
            f"photocluster:cluster_running:{event_id}",
            f"recluster-lock:{event_id}",
        ]
        # Scan for incremental bucket dedup keys
        pattern = f"photocluster:cluster_triggered:{event_id}:*"
        cursor = 0
        while True:
            cursor, keys = _redis.scan(cursor, match=pattern, count=100)
            keys_to_delete.extend(k.decode() if isinstance(k, bytes) else k for k in keys)
            if cursor == 0:
                break

        # Reset new_photos_since_final to 0 (don't delete — future uploads increment from 0)
        _redis.set(f"photocluster:new_photos_since_final:{event_id}", "0", ex=_7DAYS)

        deleted = _redis.delete(*keys_to_delete) if keys_to_delete else 0
        logger.info("Cleaned up %d Redis keys for event=%s", deleted, event_id)
        return {"event_id": event_id, "deleted_keys": deleted}
    except Exception as exc:
        logger.exception("cleanup_event_redis_keys failed event=%s", event_id)
        raise self.retry(exc=exc)


# ── Task 2: Cluster faces in event and assign to global clusters ──────────────

@celery_app.task(
    name="app.workers.celery_app.cluster_and_assign_task",
    bind=True,
    max_retries=2,
    default_retry_delay=120,
)
def cluster_and_assign_task(self, event_id: str, final: bool = False) -> dict:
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
        # Debounce lock: signals extraction workers that clustering is active
        _redis.set(f"photocluster:cluster_running:{event_id}", "1", ex=1800)  # 30min TTL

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
            threshold = 1.0 - settings.lq_assignment_threshold  # 0.55 similarity for LQ (stricter than HQ 0.50)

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
                lq_within_groups = group_faces_within_event(lq_unmatched, eps=settings.lq_dbscan_eps)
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
                db.execute(text(f"""
                    INSERT INTO clusters (id, centroid, face_count, event_count)
                    VALUES ('{cluster_id}'::uuid, ARRAY{upd.new_centroid.tolist()}::vector, {upd.new_face_count}, 1)
                    ON CONFLICT (id) DO NOTHING
                """))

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

                # Deduplicate by (cluster_id, pose_type) — multiple within-event groups
                # can map to the same global cluster, producing duplicate anchor rows that
                # cause ON CONFLICT DO UPDATE to fail ("cannot affect row a second time").
                _anchor_dedup: dict[tuple[str, str], dict] = {}
                for _ar in anchor_rows:
                    _key = (_ar["cluster_id"], _ar["pose_type"])
                    if _key not in _anchor_dedup or _ar["quality_score"] > _anchor_dedup[_key]["quality_score"]:
                        _anchor_dedup[_key] = _ar
                anchor_rows = list(_anchor_dedup.values())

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
                db.execute(text(f"""
                    INSERT INTO clusters (id, centroid, face_count, event_count)
                    VALUES ('{upd.cluster_id}'::uuid, ARRAY{upd.new_centroid.tolist()}::vector, {upd.new_face_count}, 1)
                    ON CONFLICT (id) DO NOTHING
                """))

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

        # ── Promote cluster avatars via server-side S3 copy (Fix A) ─────────
        # copy_object is free (no data transfer): temp-crops/{event_id}/{face_id}.jpg
        # → avatars/{cluster_id}.jpg.  Crops were written during extraction so no
        # re-download of the original photo is needed.
        if best_face_per_cluster:
            avatar_copies = [
                (f"temp-crops/{event_id}/{fid_score[0]}.jpg", f"avatars/{cid}.jpg", cid)
                for cid, fid_score in best_face_per_cluster.items()
                if fid_score[0] is not None
            ]
            avatar_keys: dict[str, str] = {}
            with ThreadPoolExecutor(max_workers=16) as executor:
                futures = {
                    executor.submit(copy_object, src, dst): cid
                    for src, dst, cid in avatar_copies
                }
                for future in as_completed(futures):
                    cid = futures[future]
                    try:
                        future.result()
                        avatar_keys[cid] = f"avatars/{cid}.jpg"
                    except Exception:
                        logger.exception("Avatar copy failed for cluster %s", cid)

            if avatar_keys:
                with get_sync_session() as db:
                    for cid, key in avatar_keys.items():
                        db.execute(
                            text("UPDATE clusters SET representative_s3_key = :key WHERE id = :id"),
                            {"key": key, "id": uuid.UUID(cid)},
                        )
                    db.commit()

        # ── Delete temp-crops for this event (avatars already promoted) ────
        try:
            deleted = delete_event_temp_crops(event_id)
            logger.info("Deleted %d temp crops for event %s", deleted, event_id)
        except Exception:
            logger.warning("Temp crop cleanup failed for event %s — will retry on next recluster", event_id)

        total_assigned = len(assignments) + len(lq_assignments) + len(lq_new_assignments)
        result = {
            "event_id": event_id,
            "assigned": total_assigned,
            "hq_assigned": len(assignments),
            "lq_assigned": len(lq_assignments),
            "lq_new_clusters": len(lq_new_updates),
            "new_clusters": len(new_cluster_ids),
            "matched_clusters": len(updates) - (len(new_cluster_ids) - len(lq_new_updates)),
        }

        _redis.delete(f"photocluster:cluster_running:{event_id}")
        result["final"] = final

        if final:
            lock_key = f"recluster-lock:{event_id}"
            if _redis.set(lock_key, "1", nx=True, ex=_RECLUSTER_COUNTDOWN + 60):
                nightly_recluster_event.apply_async(
                    args=[event_id], queue="cluster", countdown=_RECLUSTER_COUNTDOWN
                )
                logger.info("Scheduled nightly_recluster_event for event=%s", event_id)
            # Cleanup all transient Redis keys now that finalization is complete
            cleanup_event_redis_keys.apply_async(args=[event_id], queue="cluster", countdown=60)

        return result

    except Exception as exc:
        _redis.delete(f"photocluster:cluster_running:{event_id}")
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
