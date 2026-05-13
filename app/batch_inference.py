"""
AWS Batch job entry point — runs inside the GPU container.
Environment variables injected by Batch:
  PHOTO_IDS  JSON array of photo UUIDs
  EVENT_ID   event UUID
"""
from __future__ import annotations

import io, json, logging, os, sys, time, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
import numpy as np
import redis as redis_client
from celery import Celery as _Celery
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import Face, Photo

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger(__name__)
settings = get_settings()

_cw = boto3.client("cloudwatch", region_name=settings.aws_region)
_NAMESPACE = "PhotoCluster/Extraction"


def main() -> None:
    photo_ids: list[str] = json.loads(os.environ.get("PHOTO_IDS", "[]"))
    event_id: str = os.environ.get("EVENT_ID", "")
    if not photo_ids or not event_id:
        logger.error("PHOTO_IDS or EVENT_ID env vars missing")
        sys.exit(1)

    t0 = time.time()

    engine = create_engine(
        settings.database_url.replace("+asyncpg", "+psycopg2"),
        pool_pre_ping=True,
    )
    s3 = boto3.client("s3", region_name=settings.aws_region)
    r = redis_client.from_url(settings.redis_url)

    # ── Idempotency: skip photos already done ─────────────────────────────────
    with Session(engine) as db:
        done_ids: set[str] = {
            str(row) for row in db.scalars(
                select(Photo.id)
                .where(Photo.id.in_([uuid.UUID(pid) for pid in photo_ids]))
                .where(Photo.status == "done")
            ).all()
        }
    photo_ids = [pid for pid in photo_ids if pid not in done_ids]
    if not photo_ids:
        logger.info("All photos already processed — skipping (idempotent retry)")
        return

    logger.info("Processing %d photos (%d already done)", len(photo_ids), len(done_ids))

    # ── Fetch photo metadata ───────────────────────────────────────────────────
    with Session(engine) as db:
        rows = db.execute(
            select(Photo.id, Photo.s3_key)
            .where(Photo.id.in_([uuid.UUID(pid) for pid in photo_ids]))
        ).all()
        photo_map = {str(row.id): row.s3_key for row in rows}

    # ── Run extraction per photo ───────────────────────────────────────────────
    fa = _init_insightface()
    batch_results: list[dict] = []
    failed_pids: list[str] = []

    for pid in photo_ids:
        s3_key = photo_map.get(pid)
        if not s3_key:
            continue
        try:
            result = _extract_photo(pid, s3_key, event_id, fa, s3)
            batch_results.append(result)
        except Exception as exc:
            logger.error("Extraction failed photo=%s: %s", pid, exc)
            failed_pids.append(pid)
            r.hset(f"photocluster:dlq:{event_id}", pid, str(exc))
            r.expire(f"photocluster:dlq:{event_id}", settings.dead_letter_ttl)

    # ── Bulk DB insert + parallel crop upload ─────────────────────────────────
    total_faces = 0
    if batch_results:
        total_faces = _persist_results(batch_results, failed_pids, engine, s3)

    # ── Increment counter once per successfully processed photo ───────────────
    for _ in range(len(batch_results)):
        _maybe_trigger_cluster(r, event_id)

    # ── Emit CloudWatch metrics ────────────────────────────────────────────────
    _emit_metrics(
        total_photos=len(photo_ids),
        total_faces=total_faces,
        failed_photos=len(failed_pids),
        elapsed_seconds=time.time() - t0,
    )


def _init_insightface():
    from insightface.app import FaceAnalysis
    fa = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    fa.prepare(ctx_id=0, det_size=(640, 640))
    return fa


def _extract_photo(pid: str, s3_key: str, event_id: str, fa, s3) -> dict:
    """Download + run InsightFace. Returns {pid, face_rows, crop_uploads}. No DB writes."""
    obj = s3.get_object(Bucket=settings.s3_bucket, Key=s3_key)
    img = np.array(Image.open(io.BytesIO(obj["Body"].read())).convert("RGB"))

    h, w = img.shape[:2]
    if max(h, w) > 1600:
        scale = 1600 / max(h, w)
        img = np.array(Image.fromarray(img).resize(
            (int(w * scale), int(h * scale)), Image.BILINEAR))

    faces = fa.get(img)
    face_rows: list[Face] = []
    crop_uploads: list[tuple[str, bytes]] = []

    for f in faces:
        x1, y1, x2, y2 = [int(v) for v in f.bbox]
        buf = io.BytesIO()
        Image.fromarray(img[max(0, y1):y2, max(0, x1):x2]).save(buf, format="JPEG", quality=85)

        face_id = str(uuid.uuid4())
        crop_uploads.append((f"temp-crops/{event_id}/{face_id}.jpg", buf.getvalue()))
        face_rows.append(Face(
            id=uuid.UUID(face_id),
            photo_id=uuid.UUID(pid),
            event_id=uuid.UUID(event_id),
            cluster_id=None,
            bbox_x=x1,
            bbox_y=y1,
            bbox_w=x2 - x1,
            bbox_h=y2 - y1,
            detection_score=float(f.det_score),
            embedding=f.normed_embedding.tolist(),
            is_low_quality=float(f.det_score) < 0.70,
        ))

    return {"pid": pid, "face_rows": face_rows, "crop_uploads": crop_uploads}


def _persist_results(results: list[dict], failed_pids: list[str], engine, s3) -> int:
    """
    Upload all crops in parallel, then bulk-insert all Face rows in one statement.
    ON CONFLICT DO NOTHING makes retries safe.
    Returns total face count.
    """
    all_face_rows: list[Face] = []
    for r in results:
        all_face_rows.extend(r["face_rows"])

    # Parallel crop uploads (16 threads)
    all_crops = [(key, data) for r in results for key, data in r["crop_uploads"]]
    if all_crops:
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = {
                pool.submit(
                    s3.put_object,
                    Bucket=settings.s3_bucket,
                    Key=key,
                    Body=data,
                    ContentType="image/jpeg",
                ): key
                for key, data in all_crops
            }
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception:
                    logger.warning("Crop upload failed: %s", futures[fut])

    # Single bulk insert for all faces in this job
    with Session(engine) as db:
        if all_face_rows:
            face_dicts = [
                {c.key: getattr(f, c.key) for c in Face.__table__.columns}
                for f in all_face_rows
            ]
            db.execute(
                pg_insert(Face)
                .values(face_dicts)
                .on_conflict_do_nothing(index_elements=["id"])
            )

        for r in results:
            db.execute(
                Photo.__table__.update()
                .where(Photo.id == uuid.UUID(r["pid"]))
                .values(status="done", face_count=len(r["face_rows"]))
            )

        for pid in failed_pids:
            db.execute(
                Photo.__table__.update()
                .where(Photo.id == uuid.UUID(pid))
                .values(status="failed")
            )

        db.commit()

    return len(all_face_rows)


def _maybe_trigger_cluster(r: redis_client.Redis, event_id: str) -> None:
    """Trigger incremental cluster every N photos; final cluster when all done."""
    count = r.incr(f"photocluster:extracted:{event_id}")
    threshold = settings.incremental_cluster_threshold

    # Incremental trigger every threshold photos
    batch = count // threshold
    if count % threshold == 0 and batch > 0:
        flag_key = f"photocluster:cluster_triggered:{event_id}:{batch}"
        if r.set(flag_key, 1, nx=True, ex=3600):
            _send_celery_task(
                "app.workers.celery_app.cluster_and_assign_task",
                args=[event_id],
                queue="cluster",
                countdown=5,
            )
            logger.info("Incremental cluster triggered count=%d event=%s", count, event_id)

    # Final trigger when all expected photos are extracted
    total_raw = r.get(f"photocluster:total_photos:{event_id}")
    if total_raw and count >= int(total_raw):
        flag_key = f"photocluster:final_cluster_triggered:{event_id}"
        if r.set(flag_key, 1, nx=True, ex=86400):
            _send_celery_task(
                "app.workers.celery_app.cluster_and_assign_task",
                args=[event_id],
                kwargs={"final": True},
                queue="cluster",
                countdown=10,
            )
            logger.info("Final cluster triggered count=%d event=%s", count, event_id)


def _send_celery_task(
    name: str,
    args: list | None = None,
    kwargs: dict | None = None,
    queue: str = "default",
    countdown: int = 0,
) -> None:
    """Send a Celery task via the broker without importing celery_app."""
    _Celery(broker=settings.redis_url).send_task(
        name,
        args=args or [],
        kwargs=kwargs or {},
        queue=queue,
        countdown=countdown,
    )


def _emit_metrics(
    total_photos: int,
    total_faces: int,
    failed_photos: int,
    elapsed_seconds: float,
) -> None:
    try:
        _cw.put_metric_data(
            Namespace=_NAMESPACE,
            MetricData=[
                {"MetricName": "PhotosProcessed",   "Value": total_photos,                           "Unit": "Count"},
                {"MetricName": "FacesExtracted",    "Value": total_faces,                            "Unit": "Count"},
                {"MetricName": "PhotosFailed",      "Value": failed_photos,                          "Unit": "Count"},
                {"MetricName": "ExtractionLatency", "Value": elapsed_seconds / max(total_photos, 1), "Unit": "Seconds"},
            ],
        )
    except Exception:
        logger.warning("CloudWatch emit failed — non-fatal")


if __name__ == "__main__":
    main()
