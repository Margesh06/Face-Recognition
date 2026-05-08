#!/usr/bin/env python3
"""
Bulk import script for existing 800,000 photos.

Usage:
    python scripts/bulk_import.py \
        --source-dir /mnt/photos \
        --event-slug "archive-2024" \
        --workers 16 \
        --batch-size 100

Or for S3-hosted photos already in a bucket (just register + queue):
    python scripts/bulk_import.py \
        --s3-prefix "events/archive-2024/" \
        --event-slug "archive-2024" \
        --workers 16

Strategy:
  - Split 8L photos into batches of --batch-size
  - For each batch, create Photo DB rows and queue extract_faces_task
  - After all photos processed clustering auto-triggers via cluster_and_assign_task
  - Cross-event person matching uses pgvector ANN on cluster centroids
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterator, Optional

import boto3
from sqlalchemy import select

# Add app to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_settings
from app.db import get_sync_session
from app.models import Event, Photo
from app.storage.s3 import upload_bytes, _s3_client
from app.workers.celery_app import (
    cluster_and_assign_task,
    extract_faces_task,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
settings = get_settings()

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def iter_local_files(source_dir: str) -> Iterator[Path]:
    for root, _, files in os.walk(source_dir):
        for fname in files:
            p = Path(root) / fname
            if p.suffix.lower() in SUPPORTED_EXTS:
                yield p


def iter_s3_keys(s3_prefix: str) -> Iterator[str]:
    s3 = _s3_client()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=settings.s3_bucket, Prefix=s3_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if any(key.lower().endswith(ext) for ext in SUPPORTED_EXTS):
                yield key


def ensure_event(slug: str, name: Optional[str] = None) -> str:
    with get_sync_session() as db:
        event = db.scalar(select(Event).where(Event.slug == slug))
        if not event:
            event = Event(
                id=uuid.uuid4(),
                slug=slug,
                name=name or slug.replace("-", " ").title(),
                status="active",
            )
            db.add(event)
            db.commit()
            logger.info("Created event: %s", slug)
        return str(event.id)


def register_and_queue_photo(
    event_id: str,
    s3_key: str,
    original_name: Optional[str] = None,
    file_size: Optional[int] = None,
    content_hash: Optional[str] = None,
) -> Optional[str]:
    """Register Photo row in DB and queue extraction. Skip if already exists."""
    with get_sync_session() as db:
        # Prefer hash-based dedup (catches re-uploads with different s3_key); fall back to s3_key.
        if content_hash:
            existing = db.scalar(
                select(Photo).where(Photo.event_id == uuid.UUID(event_id),
                                    Photo.content_hash == content_hash)
            )
        else:
            existing = db.scalar(select(Photo).where(Photo.s3_key == s3_key))
        if existing:
            return None  # already imported

        photo_id = str(uuid.uuid4())
        photo = Photo(
            id=uuid.UUID(photo_id),
            event_id=uuid.UUID(event_id),
            s3_key=s3_key,
            content_hash=content_hash,
            original_name=original_name,
            file_size=file_size,
            status="pending",
        )
        db.add(photo)
        db.commit()

    extract_faces_task.apply_async(args=[photo_id], queue="extract")
    return photo_id


def upload_and_register(
    file_path: Path,
    event_id: str,
    slug: str,
) -> Optional[str]:
    """Upload file to S3, then register + queue."""
    data = file_path.read_bytes()
    h = hashlib.sha256(data).hexdigest()
    ext = file_path.suffix.lower().lstrip(".")
    photo_id_tmp = str(uuid.uuid4())
    s3_key = f"events/{slug}/{h[:2]}/{h[2:4]}/{photo_id_tmp}.{ext}"

    upload_bytes(data, s3_key, content_type=f"image/{ext}")
    return register_and_queue_photo(
        event_id=event_id,
        s3_key=s3_key,
        content_hash=h,
        original_name=file_path.name,
        file_size=len(data),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk import photos into PhotoCluster")
    parser.add_argument("--source-dir", help="Local directory of photos")
    parser.add_argument("--s3-prefix", help="S3 prefix for already-uploaded photos")
    parser.add_argument("--event-slug", required=True, help="Event slug")
    parser.add_argument("--event-name", help="Human-readable event name")
    parser.add_argument("--workers", type=int, default=8, help="Parallel upload threads")
    parser.add_argument("--batch-size", type=int, default=200, help="Photos per Celery batch")
    parser.add_argument("--skip-cluster", action="store_true",
                        help="Skip clustering (queue manually later)")
    args = parser.parse_args()

    if not args.source_dir and not args.s3_prefix:
        parser.error("Provide --source-dir or --s3-prefix")

    event_id = ensure_event(args.event_slug, args.event_name)
    logger.info("Event ID: %s", event_id)

    start = time.time()
    queued = 0
    skipped = 0

    if args.source_dir:
        files = list(iter_local_files(args.source_dir))
        logger.info("Found %d files in %s", len(files), args.source_dir)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(upload_and_register, f, event_id, args.event_slug): f
                for f in files
            }
            for i, fut in enumerate(as_completed(futures), 1):
                result = fut.result()
                if result:
                    queued += 1
                else:
                    skipped += 1
                if i % 1000 == 0:
                    elapsed = time.time() - start
                    logger.info(
                        "[%d/%d] queued=%d skipped=%d  %.0f photos/s",
                        i, len(files), queued, skipped, i / elapsed,
                    )

    elif args.s3_prefix:
        logger.info("Scanning S3 prefix: %s", args.s3_prefix)
        keys = list(iter_s3_keys(args.s3_prefix))
        logger.info("Found %d S3 objects", len(keys))

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(register_and_queue_photo, event_id, key): key
                for key in keys
            }
            for i, fut in enumerate(as_completed(futures), 1):
                result = fut.result()
                if result:
                    queued += 1
                else:
                    skipped += 1
                if i % 1000 == 0:
                    logger.info("[%d/%d] queued=%d skipped=%d", i, len(keys), queued, skipped)

    elapsed = time.time() - start
    logger.info(
        "Import complete: queued=%d  skipped=%d  time=%.1fs",
        queued, skipped, elapsed,
    )

    if not args.skip_cluster:
        logger.info(
            "Clustering will auto-trigger once all workers finish extraction.\n"
            "You can also force it now:\n"
            "  celery -A app.workers.celery_app call cluster_and_assign_task --args='[\"%s\"]'",
            event_id,
        )

    logger.info(
        "\nMonitor progress:\n"
        "  Flower UI:  http://localhost:5555\n"
        "  Pending:    SELECT status, COUNT(*) FROM photos WHERE event_id='%s' GROUP BY status;\n"
        "  Faces:      SELECT COUNT(*) FROM faces f JOIN photos p ON f.photo_id=p.id WHERE p.event_id='%s';\n",
        event_id, event_id,
    )


if __name__ == "__main__":
    main()
