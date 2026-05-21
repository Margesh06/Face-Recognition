"""
FastAPI application — simplified for user-level clustering.

Key endpoints:

  POST /api/v1/events/{slug}/photos
       Upload photos (≤500 per request). Triggers face extraction → clustering automatically.

  POST /api/v1/events/{slug}/photos/prepare
       Bulk upload step 1: send [{filename, content_hash, file_size, content_type}] (≤5000).
       Returns presigned S3 PUT URLs for new files; marks duplicates.

  POST /api/v1/events/{slug}/photos/confirm
       Bulk upload step 2: confirm which files landed in S3.
       Creates DB rows in bulk + queues extraction. Use after browser PUTs to S3.

  GET  /api/v1/events/{slug}/gallery
       All photos in an event (paginated, with face cluster_ids per photo).

  GET  /api/v1/events/{slug}/clusters
       All person clusters seen in this event (with avatars + photo counts).

  GET  /api/v1/clusters/{cluster_id}/gallery
       All photos of this person, GROUPED BY EVENT.
       This is the main "show someone's photos" endpoint.

  GET  /api/v1/clusters/{cluster_id}/events/{slug}/photos
       This person's photos filtered to one specific event.

  POST /api/v1/clusters/{cluster_id}/name
       Label a cluster with a display name ("Priya").

  POST /api/v1/admin/reprocess/{slug}
       Re-trigger extraction + clustering for an event.

  POST /api/v1/search/selfie
       USER endpoint: upload a selfie → get back all your photos across events.
       Optionally filter to a specific event with ?event_slug=slug.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from datetime import datetime
from typing import Optional

from collections import defaultdict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select, func, distinct, text
from sqlalchemy.ext.asyncio import AsyncSession
import redis as redis_client

from app.config import get_settings
from app.db import get_async_session
from app.models import Cluster, ClusterMerge, Event, Face, Photo
from app.storage.s3 import generate_presigned_url, generate_presigned_put_url, upload_bytes_async
from app.workers.celery_app import (
    cluster_and_assign_task,
    extract_faces_task,
    extract_faces_batch_task,
)
from app.core.face_extractor import extract_faces_cpu


def _chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

logger = logging.getLogger(__name__)
settings = get_settings()

_redis = redis_client.from_url(settings.redis_url)


def _record_confirm_in_redis(event_id_str: str, photo_ids: list[str]) -> int:
    """
    Atomically update all Redis tracking keys for a confirm/upload call.
    Uses SETNX per photo_id for idempotency — retried calls don't inflate counters.
    Returns the number of genuinely new (not already counted) photo_ids.
    """
    import time
    _7DAYS = 7 * 86400

    new_photo_ids = []
    for pid in photo_ids:
        key = f"photocluster:processed_photo:{pid}"
        if _redis.set(key, "1", nx=True, ex=_7DAYS):
            new_photo_ids.append(pid)

    count = len(new_photo_ids)
    if count == 0:
        return 0

    pipe = _redis.pipeline(transaction=False)
    # Backward-compat countdown counter
    pipe.incrby(f"photo-remaining:{event_id_str}", count)
    pipe.expire(f"photo-remaining:{event_id_str}", 86400)
    # New tracking keys
    pipe.incrby(f"photocluster:total_photos:{event_id_str}", count)
    pipe.expire(f"photocluster:total_photos:{event_id_str}", _7DAYS)
    pipe.set(f"photocluster:last_confirm:{event_id_str}", int(time.time()))
    pipe.expire(f"photocluster:last_confirm:{event_id_str}", _7DAYS)
    # Reset final-cluster dedup flags so new upload sessions re-arm
    pipe.delete(f"photocluster:final_cluster_triggered:{event_id_str}")
    pipe.delete(f"photocluster:final_check_scheduled:{event_id_str}")
    # Track photos added since last final cluster (reset to 0 after each final run)
    pipe.incrby(f"photocluster:new_photos_since_final:{event_id_str}", count)
    pipe.expire(f"photocluster:new_photos_since_final:{event_id_str}", _7DAYS)
    pipe.execute()
    return count


app = FastAPI(title="PhotoCluster API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse("app/static/index.html")


# ── Response models ───────────────────────────────────────────────────────────

class PhotoOut(BaseModel):
    id: str
    event_slug: str
    thumb_url: Optional[str]
    original_url: Optional[str]
    width: Optional[int]
    height: Optional[int]
    face_count: int
    taken_at: Optional[datetime]
    cluster_ids: list[str] = []   # which person clusters appear in this photo


class ClusterOut(BaseModel):
    id: str
    display_name: Optional[str]
    avatar_url: Optional[str]
    face_count: int
    event_count: int


class EventPhotosForCluster(BaseModel):
    """One group in the person gallery: all photos in a single event."""
    event_id: str
    event_slug: str
    event_name: str
    photo_count: int
    photos: list[PhotoOut]


class PersonGallery(BaseModel):
    """Full gallery for a person cluster, grouped by event."""
    cluster_id: str
    display_name: Optional[str]
    avatar_url: Optional[str]
    total_photos: int
    events: list[EventPhotosForCluster]


class PaginatedPhotos(BaseModel):
    items: list[PhotoOut]
    total: int
    page: int
    page_size: int
    pages: int


class UploadResponse(BaseModel):
    event_slug: str
    uploaded: int
    queued: int
    skipped_duplicates: int
    photo_ids: list[str]


# ── Bulk upload (presigned URL flow) ──────────────────────────────────────────

class PrepareItem(BaseModel):
    filename: str
    content_hash: str   # SHA-256 hex — computed in browser via WebCrypto
    file_size: int
    content_type: str   # e.g. "image/jpeg"


class PrepareResult(BaseModel):
    content_hash: str
    status: str         # "new" | "duplicate"
    photo_id: Optional[str] = None
    upload_url: Optional[str] = None   # presigned S3 PUT URL (only when status="new")
    s3_key: Optional[str] = None


class PrepareResponse(BaseModel):
    event_slug: str
    items: list[PrepareResult]
    new_count: int
    duplicate_count: int


class ConfirmItem(BaseModel):
    photo_id: str
    s3_key: str
    content_hash: str
    original_name: str
    file_size: int
    content_type: str


class ConfirmResponse(BaseModel):
    event_slug: str
    queued: int


# ── Soft-merge resolution helpers ────────────────────────────────────────────

async def _resolve_canonical(cid: uuid.UUID, db: AsyncSession) -> uuid.UUID:
    """
    Follow the soft-merge chain to the final winner (multi-hop: A→B→C returns C).
    Falls back to cid if no uncompacted merge exists. Max 5 hops guards against cycles.
    """
    seen = {cid}
    for _ in range(5):
        row = (await db.execute(
            text(
                "SELECT winner_id FROM cluster_merges "
                "WHERE loser_id = :cid AND is_compacted = FALSE"
            ),
            {"cid": cid},
        )).fetchone()
        if row is None:
            break
        next_id = row.winner_id
        if next_id in seen:
            break   # cycle guard
        seen.add(next_id)
        cid = next_id
    return cid


async def _get_cluster_family(cid: uuid.UUID, db: AsyncSession) -> list[uuid.UUID]:
    """
    Return [cid] + all cluster_ids that have been soft-merged into cid (not yet compacted).
    Used so gallery queries include faces whose cluster_id hasn't been compacted yet.
    """
    rows = (await db.execute(
        text(
            "SELECT loser_id FROM cluster_merges "
            "WHERE winner_id = :cid AND is_compacted = FALSE"
        ),
        {"cid": cid},
    )).fetchall()
    return [cid] + [r.loser_id for r in rows]


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _get_event(slug: str, db: AsyncSession) -> Event:
    result = await db.execute(select(Event).where(Event.slug == slug))
    event = result.scalar_one_or_none()
    if not event:
        raise HTTPException(404, f"Event '{slug}' not found")
    return event


async def _get_or_create_event(slug: str, db: AsyncSession) -> Event:
    result = await db.execute(select(Event).where(Event.slug == slug))
    event = result.scalar_one_or_none()
    if not event:
        event = Event(id=uuid.uuid4(), slug=slug, name=slug.replace("-", " ").title())
        db.add(event)
        await db.commit()
        await db.refresh(event)
    return event


def _photo_to_out_from_map(
    photo: Photo,
    event_slug: str,
    photo_cluster_map: dict[str, list[str]],
) -> PhotoOut:
    """Convert a Photo ORM row to PhotoOut using a pre-fetched photo→cluster map."""
    return PhotoOut(
        id=str(photo.id),
        event_slug=event_slug,
        thumb_url=generate_presigned_url(photo.s3_thumb_key),
        original_url=generate_presigned_url(photo.s3_key),
        width=photo.width,
        height=photo.height,
        face_count=photo.face_count,
        taken_at=photo.taken_at,
        cluster_ids=photo_cluster_map.get(str(photo.id), []),
    )


async def _fetch_photo_cluster_map(
    photo_ids: list,
    db: AsyncSession,
) -> dict[str, list[str]]:
    """
    Fetch all photo→canonical_cluster mappings in ONE query.
    Resolves soft-merges so uncompacted merges are visible.
    """
    if not photo_ids:
        return {}
    cluster_rows = await db.execute(
        text("""
            SELECT f.photo_id, COALESCE(cm.winner_id, f.cluster_id) AS canonical_id
            FROM faces f
            LEFT JOIN cluster_merges cm
              ON cm.loser_id = f.cluster_id AND cm.is_compacted = FALSE
            WHERE f.photo_id = ANY(:ids) AND f.cluster_id IS NOT NULL
        """),
        {"ids": photo_ids},
    )
    photo_cluster_map: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for row in cluster_rows.fetchall():
        pid = str(row.photo_id)
        cid = str(row.canonical_id)
        if cid not in seen[pid]:
            seen[pid].add(cid)
            photo_cluster_map[pid].append(cid)
    return dict(photo_cluster_map)


async def _photo_to_out(photo: Photo, event_slug: str, db: AsyncSession) -> PhotoOut:
    """Single-photo fallback (used by person_photos_in_event). Prefer _fetch_photo_cluster_map for batches."""
    photo_cluster_map = await _fetch_photo_cluster_map([photo.id], db)
    return _photo_to_out_from_map(photo, event_slug, photo_cluster_map)


# ── UPLOAD ────────────────────────────────────────────────────────────────────

@app.post("/api/v1/events/{slug}/photos", response_model=UploadResponse)
async def upload_photos(
    slug: str,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_async_session),
):
    if len(files) > settings.max_upload_files:
        raise HTTPException(400, f"Max {settings.max_upload_files} files per request")

    event = await _get_or_create_event(slug, db)
    photo_ids = []
    upload_coros = []

    # Pre-compute hashes for all valid files, then bulk-check for duplicates.
    candidates = []
    for file in files:
        ct = file.content_type or "image/jpeg"
        if ct not in settings.allowed_mime_types:
            continue
        data = await file.read()
        if len(data) > settings.max_file_size_mb * 1024 * 1024:
            continue
        h = hashlib.sha256(data).hexdigest()
        candidates.append((file, ct, data, h))

    # Fetch hashes that already exist for this event in one query.
    if candidates:
        incoming_hashes = [h for _, _, _, h in candidates]
        existing_hashes = set(
            (await db.scalars(
                select(Photo.content_hash)
                .where(Photo.event_id == event.id)
                .where(Photo.content_hash.in_(incoming_hashes))
            )).all()
        )
    else:
        existing_hashes = set()

    for file, ct, data, h in candidates:
        if h in existing_hashes:
            continue  # duplicate — skip silently

        ext = (file.filename or "photo.jpg").rsplit(".", 1)[-1].lower()
        photo_id = str(uuid.uuid4())
        s3_key = f"events/{slug}/{h[:2]}/{h[2:4]}/{photo_id}.{ext}"

        photo = Photo(
            id=uuid.UUID(photo_id),
            event_id=event.id,
            s3_key=s3_key,
            content_hash=h,
            original_name=file.filename,
            file_size=len(data),
            status="pending",
        )
        db.add(photo)
        photo_ids.append(photo_id)
        upload_coros.append(upload_bytes_async(data, s3_key, ct))
        existing_hashes.add(h)  # guard against duplicates within the same request

    await db.commit()
    await asyncio.gather(*upload_coros, return_exceptions=True)

    if photo_ids:
        _record_confirm_in_redis(str(event.id), photo_ids)
        for chunk in _chunks(photo_ids, settings.extract_batch_size):
            extract_faces_batch_task.apply_async(args=[chunk], queue="extract")

    skipped = len(candidates) - len(photo_ids)
    return UploadResponse(event_slug=slug, uploaded=len(photo_ids),
                          queued=len(photo_ids), skipped_duplicates=skipped,
                          photo_ids=photo_ids)


# ── BULK UPLOAD — presigned URL flow (optimised for 100k+ photos) ─────────────
#
# Step 1  POST /photos/prepare   browser sends [{filename, content_hash, file_size, content_type}]
#                                server dedupes + returns presigned S3 PUT URLs
# Step 2  browser PUTs files directly to S3 (parallel, no server involvement)
# Step 3  POST /photos/confirm   browser confirms which photo_ids landed in S3
#                                server creates DB rows + queues extraction tasks
#
# Dashboard can send up to 5 000 items per prepare/confirm call.
# For 100k photos: 20 prepare calls → parallel S3 PUTs → 20 confirm calls.

_BULK_PREPARE_LIMIT = 5_000


@app.post("/api/v1/events/{slug}/photos/prepare", response_model=PrepareResponse)
async def prepare_upload(
    slug: str,
    items: list[PrepareItem],
    db: AsyncSession = Depends(get_async_session),
):
    """
    Dedup check + presigned PUT URL generation.
    Browser must send SHA-256 hex of each file (computed via WebCrypto before calling this).
    """
    if len(items) > _BULK_PREPARE_LIMIT:
        raise HTTPException(400, f"Max {_BULK_PREPARE_LIMIT} items per prepare call")

    event = await _get_or_create_event(slug, db)

    # Bulk dedup: one query for all incoming hashes
    incoming_hashes = [i.content_hash for i in items]
    existing_hashes: set[str] = set(
        (await db.scalars(
            select(Photo.content_hash)
            .where(Photo.event_id == event.id)
            .where(Photo.content_hash.in_(incoming_hashes))
        )).all()
    )

    results: list[PrepareResult] = []
    seen_in_batch: set[str] = set()

    for item in items:
        h = item.content_hash

        if h in existing_hashes or h in seen_in_batch:
            results.append(PrepareResult(content_hash=h, status="duplicate"))
            continue

        ext = item.filename.rsplit(".", 1)[-1].lower() if "." in item.filename else "jpg"
        photo_id = str(uuid.uuid4())
        s3_key = f"events/{slug}/{h[:2]}/{h[2:4]}/{photo_id}.{ext}"
        upload_url = generate_presigned_put_url(s3_key, item.content_type)

        results.append(PrepareResult(
            content_hash=h,
            status="new",
            photo_id=photo_id,
            upload_url=upload_url,
            s3_key=s3_key,
        ))
        seen_in_batch.add(h)

    new_count = sum(1 for r in results if r.status == "new")
    return PrepareResponse(
        event_slug=slug,
        items=results,
        new_count=new_count,
        duplicate_count=len(results) - new_count,
    )


@app.post("/api/v1/events/{slug}/photos/confirm", response_model=ConfirmResponse)
async def confirm_upload(
    slug: str,
    items: list[ConfirmItem],
    db: AsyncSession = Depends(get_async_session),
):
    """
    Called after browser has successfully PUT files to S3.
    Creates Photo DB rows in bulk and queues face extraction.
    """
    if len(items) > _BULK_PREPARE_LIMIT:
        raise HTTPException(400, f"Max {_BULK_PREPARE_LIMIT} items per confirm call")
    if not items:
        return ConfirmResponse(event_slug=slug, queued=0)

    event = await _get_or_create_event(slug, db)

    # Guard 1: skip photo_ids already in DB (idempotent retry safety)
    incoming_ids = [uuid.UUID(i.photo_id) for i in items]
    existing_ids: set[str] = set(
        str(r) for r in (await db.scalars(
            select(Photo.id).where(Photo.id.in_(incoming_ids))
        )).all()
    )

    # Guard 2: skip content_hashes already in DB for this event.
    # Catches the case where the same file was issued different photo_ids across
    # multiple prepare calls (browser retry / duplicate upload session) before any
    # confirm committed a Photo row.
    incoming_hashes = [i.content_hash for i in items if i.photo_id not in existing_ids]
    existing_hashes: set[str] = set(
        (await db.scalars(
            select(Photo.content_hash)
            .where(Photo.event_id == event.id)
            .where(Photo.content_hash.in_(incoming_hashes))
        )).all()
    ) if incoming_hashes else set()

    photo_ids: list[str] = []
    seen_hashes: set[str] = set()  # within-call dedup for repeated hashes in same batch

    for item in items:
        if item.photo_id in existing_ids:
            continue
        if item.content_hash in existing_hashes or item.content_hash in seen_hashes:
            continue
        db.add(Photo(
            id=uuid.UUID(item.photo_id),
            event_id=event.id,
            s3_key=item.s3_key,
            content_hash=item.content_hash,
            original_name=item.original_name,
            file_size=item.file_size,
            status="pending",
        ))
        photo_ids.append(item.photo_id)
        seen_hashes.add(item.content_hash)

    await db.commit()

    if photo_ids:
        _record_confirm_in_redis(str(event.id), photo_ids)
        for chunk in _chunks(photo_ids, settings.extract_batch_size):
            extract_faces_batch_task.apply_async(args=[chunk], queue="extract")

    return ConfirmResponse(event_slug=slug, queued=len(photo_ids))


# ── EVENT GALLERY (flat, for browsing the event) ──────────────────────────────

@app.get("/api/v1/events/{slug}/gallery", response_model=PaginatedPhotos)
async def event_gallery(
    slug: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_async_session),
):
    event = await _get_event(slug, db)
    total = await db.scalar(select(func.count(Photo.id)).where(Photo.event_id == event.id))
    photos = (await db.execute(
        select(Photo)
        .where(Photo.event_id == event.id)
        .order_by(Photo.taken_at.desc().nulls_last(), Photo.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    )).scalars().all()

    photo_cluster_map = await _fetch_photo_cluster_map([p.id for p in photos], db)
    items = [_photo_to_out_from_map(p, slug, photo_cluster_map) for p in photos]
    return PaginatedPhotos(items=items, total=total, page=page, page_size=page_size,
                           pages=max(1, -(-total // page_size)))


# ── CLUSTERS IN EVENT (persons seen in this event) ────────────────────────────

@app.get("/api/v1/events/{slug}/clusters", response_model=list[ClusterOut])
async def event_clusters(
    slug: str,
    db: AsyncSession = Depends(get_async_session),
):
    """All person clusters (people) seen in this event, with photo counts."""
    event = await _get_event(slug, db)

    # Resolve through soft-merge map: faces whose cluster was merged show under the winner
    canon_rows = (await db.execute(
        text(
            "SELECT COALESCE(cm.winner_id, f.cluster_id) AS canonical_id, "
            "       COUNT(DISTINCT f.photo_id) AS photo_count "
            "FROM faces f "
            "LEFT JOIN cluster_merges cm "
            "  ON cm.loser_id = f.cluster_id AND cm.is_compacted = FALSE "
            "WHERE f.event_id = :event_id AND f.cluster_id IS NOT NULL "
            "GROUP BY canonical_id "
            "ORDER BY photo_count DESC"
        ),
        {"event_id": event.id},
    )).fetchall()

    cluster_objs = {}
    if canon_rows:
        cids = [r.canonical_id for r in canon_rows]
        for c in (await db.execute(select(Cluster).where(Cluster.id.in_(cids)))).scalars().all():
            cluster_objs[c.id] = c

    return [
        ClusterOut(
            id=str(r.canonical_id),
            display_name=cluster_objs[r.canonical_id].display_name if r.canonical_id in cluster_objs else None,
            avatar_url=generate_presigned_url(
                cluster_objs[r.canonical_id].representative_s3_key
                if r.canonical_id in cluster_objs else None
            ),
            face_count=r.photo_count,
            event_count=cluster_objs[r.canonical_id].event_count if r.canonical_id in cluster_objs else 0,
        )
        for r in canon_rows
        if r.canonical_id in cluster_objs
    ]


# ── PERSON GALLERY — photos grouped by event ──────────────────────────────────

@app.get("/api/v1/clusters/{cluster_id}/gallery", response_model=PersonGallery)
async def person_gallery(
    cluster_id: str,
    db: AsyncSession = Depends(get_async_session),
):
    """
    All photos of this person, grouped by event.

    Response shape:
    {
      "cluster_id": "...",
      "display_name": "Priya",
      "events": [
        {
          "event_slug": "wedding-sharma-2024",
          "photos": [ { thumb_url, original_url, ... }, ... ]
        },
        ...
      ]
    }
    """
    try:
        cid = uuid.UUID(cluster_id)
    except ValueError:
        raise HTTPException(400, "Invalid cluster_id")

    # Follow soft-merge chain: if this cluster was merged into another, use the winner
    cid = await _resolve_canonical(cid, db)
    cluster = await db.get(Cluster, cid)
    if not cluster:
        raise HTTPException(404, "Cluster not found")

    # Include faces from soft-merged (uncompacted) loser clusters
    cluster_family = await _get_cluster_family(cid, db)

    # All events this person (+ merged clusters) appears in
    event_ids = (await db.execute(
        select(Face.event_id)
        .where(Face.cluster_id.in_(cluster_family))
        .distinct()
    )).scalars().all()

    if not event_ids:
        return PersonGallery(
            cluster_id=cluster_id,
            display_name=cluster.display_name,
            avatar_url=generate_presigned_url(cluster.representative_s3_key),
            total_photos=0,
            events=[],
        )

    # Load event metadata
    events = (await db.execute(
        select(Event).where(Event.id.in_(event_ids))
    )).scalars().all()
    event_map = {e.id: e for e in events}

    total_photos = 0
    event_groups: list[EventPhotosForCluster] = []

    for event in sorted(events, key=lambda e: e.created_at, reverse=True):
        # Distinct photos where this person (+ merged clusters) appears, in this event
        photo_ids = (await db.execute(
            select(Face.photo_id)
            .where(Face.cluster_id.in_(cluster_family))
            .where(Face.event_id == event.id)
            .distinct()
        )).scalars().all()

        photos = (await db.execute(
            select(Photo)
            .where(Photo.id.in_(photo_ids))
            .order_by(Photo.taken_at.asc().nulls_last(), Photo.created_at.asc())
        )).scalars().all()

        photo_cluster_map = await _fetch_photo_cluster_map([p.id for p in photos], db)
        photo_outs = [
            _photo_to_out_from_map(p, event.slug, photo_cluster_map)
            for p in photos
        ]

        total_photos += len(photo_outs)
        event_groups.append(EventPhotosForCluster(
            event_id=str(event.id),
            event_slug=event.slug,
            event_name=event.name,
            photo_count=len(photo_outs),
            photos=photo_outs,
        ))

    return PersonGallery(
        cluster_id=cluster_id,
        display_name=cluster.display_name,
        avatar_url=generate_presigned_url(cluster.representative_s3_key),
        total_photos=total_photos,
        events=event_groups,
    )


# ── PERSON PHOTOS FILTERED TO ONE EVENT ───────────────────────────────────────

@app.get("/api/v1/clusters/{cluster_id}/events/{slug}/photos", response_model=list[PhotoOut])
async def person_photos_in_event(
    cluster_id: str,
    slug: str,
    db: AsyncSession = Depends(get_async_session),
):
    """This person's photos in a specific event only."""
    try:
        cid = uuid.UUID(cluster_id)
    except ValueError:
        raise HTTPException(400, "Invalid cluster_id")

    cid = await _resolve_canonical(cid, db)
    cluster_family = await _get_cluster_family(cid, db)
    event = await _get_event(slug, db)

    photo_ids = (await db.execute(
        select(Face.photo_id)
        .where(Face.cluster_id.in_(cluster_family))
        .where(Face.event_id == event.id)
        .distinct()
    )).scalars().all()

    photos = (await db.execute(
        select(Photo)
        .where(Photo.id.in_(photo_ids))
        .order_by(Photo.taken_at.asc().nulls_last())
    )).scalars().all()

    photo_cluster_map = await _fetch_photo_cluster_map([p.id for p in photos], db)
    return [_photo_to_out_from_map(p, slug, photo_cluster_map) for p in photos]


# ── LABEL A CLUSTER ───────────────────────────────────────────────────────────

class LabelRequest(BaseModel):
    display_name: str


@app.post("/api/v1/clusters/{cluster_id}/name")
async def label_cluster(
    cluster_id: str,
    body: LabelRequest,
    db: AsyncSession = Depends(get_async_session),
):
    try:
        cid = uuid.UUID(cluster_id)
    except ValueError:
        raise HTTPException(400, "Invalid cluster_id")

    cluster = await db.get(Cluster, cid)
    if not cluster:
        raise HTTPException(404, "Cluster not found")

    cluster.display_name = body.display_name.strip()
    await db.commit()
    return {"cluster_id": cluster_id, "display_name": cluster.display_name}


# ── MERGE TWO CLUSTERS (manual correction) ────────────────────────────────────

class MergeRequest(BaseModel):
    into_cluster_id: str   # the cluster to keep


@app.post("/api/v1/clusters/{cluster_id}/merge")
async def merge_clusters(
    cluster_id: str,
    body: MergeRequest,
    db: AsyncSession = Depends(get_async_session),
):
    """
    Manually merge cluster_id INTO into_cluster_id.
    Use when the same person was split into two clusters.
    All faces of cluster_id are re-assigned to into_cluster_id.
    cluster_id is then deleted.
    """
    try:
        src = uuid.UUID(cluster_id)
        dst = uuid.UUID(body.into_cluster_id)
    except ValueError:
        raise HTTPException(400, "Invalid cluster_id")

    src_cluster = await db.get(Cluster, src)
    dst_cluster = await db.get(Cluster, dst)
    if not src_cluster or not dst_cluster:
        raise HTTPException(404, "One or both clusters not found")

    import numpy as np
    from app.core.clustering import weighted_centroid

    # Re-assign all faces
    await db.execute(
        Face.__table__.update()
        .where(Face.cluster_id == src)
        .values(cluster_id=dst)
    )

    # Update destination centroid
    new_centroid = weighted_centroid(
        np.array(dst_cluster.centroid, dtype=np.float32), dst_cluster.face_count,
        np.array(src_cluster.centroid, dtype=np.float32), src_cluster.face_count,
    )

    # Recount events for merged cluster
    new_event_count = await db.scalar(
        select(func.count(Face.event_id.distinct()))
        .where(Face.cluster_id == dst)
    )
    new_face_count = await db.scalar(
        select(func.count(Face.id)).where(Face.cluster_id == dst)
    )

    dst_cluster.centroid = new_centroid.tolist()
    dst_cluster.face_count = new_face_count or 0
    dst_cluster.event_count = new_event_count or 0

    await db.delete(src_cluster)
    await db.commit()

    return {"merged": cluster_id, "into": body.into_cluster_id}


# ── ADMIN: re-trigger processing ──────────────────────────────────────────────

@app.post("/api/v1/admin/reprocess/{slug}")
async def reprocess_event(
    slug: str,
    db: AsyncSession = Depends(get_async_session),
):
    event = await _get_event(slug, db)

    await db.execute(
        Photo.__table__.update()
        .where(Photo.event_id == event.id)
        .values(status="pending", face_count=0)
    )
    # Clear cluster assignments for this event's faces
    await db.execute(
        Face.__table__.update()
        .where(Face.event_id == event.id)
        .values(cluster_id=None)
    )
    await db.commit()

    photo_ids = (await db.execute(
        select(Photo.id).where(Photo.event_id == event.id)
    )).scalars().all()

    for pid in photo_ids:
        extract_faces_task.apply_async(args=[str(pid)], queue="extract")

    return {"event_slug": slug, "photos_queued": len(photo_ids)}


# ── ADMIN: dedup photos and faces already in DB ───────────────────────────────

class DedupResult(BaseModel):
    event_slug: str
    duplicate_photos_removed: int
    faces_removed: int


@app.post("/api/v1/admin/dedup-photos/{slug}", response_model=DedupResult)
async def dedup_photos(
    slug: str,
    db: AsyncSession = Depends(get_async_session),
):
    """
    Remove duplicate Photo rows (same event + content_hash) created by prior
    upload bugs. Keeps the row with status='done'; if none are done, keeps the
    oldest. Face rows cascade-delete automatically via FK ON DELETE CASCADE.
    """
    event = await _get_event(slug, db)

    dup_rows = (await db.execute(
        text("""
            SELECT content_hash,
                   array_agg(id ORDER BY
                       CASE WHEN status = 'done' THEN 0 ELSE 1 END,
                       created_at ASC
                   ) AS photo_ids
            FROM   photos
            WHERE  event_id = :event_id
              AND  content_hash IS NOT NULL
            GROUP  BY content_hash
            HAVING COUNT(*) > 1
        """),
        {"event_id": event.id},
    )).fetchall()

    photos_removed = 0
    faces_removed = 0

    for row in dup_rows:
        delete_ids = row.photo_ids[1:]   # first entry is the keeper

        face_count = (await db.scalar(
            text("SELECT COUNT(*) FROM faces WHERE photo_id = ANY(:ids)"),
            {"ids": delete_ids},
        )) or 0

        await db.execute(
            text("DELETE FROM photos WHERE id = ANY(:ids)"),
            {"ids": delete_ids},
        )

        photos_removed += len(delete_ids)
        faces_removed  += face_count

    await db.commit()
    logger.info(
        "dedup_photos: event=%s removed %d duplicate photos, %d faces",
        slug, photos_removed, faces_removed,
    )
    return DedupResult(
        event_slug=slug,
        duplicate_photos_removed=photos_removed,
        faces_removed=faces_removed,
    )


# ── SELFIE SEARCH — user finds their own photos ───────────────────────────────

class SelfieMatchResult(BaseModel):
    matched: bool
    cluster_id: Optional[str]
    similarity: float
    gallery: Optional[PersonGallery]


@app.post("/api/v1/search/selfie", response_model=SelfieMatchResult)
async def search_by_selfie(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_async_session),
):
    """
    User uploads a selfie → find their cluster → return all their photos
    grouped by event.

    Flow:
      1. Extract face embedding from selfie (InsightFace)
      2. Compare against every cluster centroid in DB (cosine similarity)
      3. If match found → return PersonGallery (photos grouped by event)
    """
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")

    # CPU-only InsightFace — API server requires no GPU (selfie_search_ctx_id = -1)
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, lambda: extract_faces_cpu(data, "selfie", min_score=0.4, min_size_px=20))

    if result.error:
        raise HTTPException(422, f"Could not process image: {result.error}")
    if not result.faces:
        raise HTTPException(422, "No face detected. Please upload a photo where your face is clearly visible and close to the camera.")

    # Pick the highest-confidence face from the selfie
    best_face = max(result.faces, key=lambda f: f.detection_score)

    # Find nearest cluster centroid via pgvector ANN
    vec_str = "[" + ",".join(f"{v:.8f}" for v in best_face.embedding.tolist()) + "]"
    threshold = 1.0 - settings.cluster_merge_threshold
    await db.execute(text(f"SET LOCAL ivfflat.probes = {settings.pgvector_probes}"))
    ann_rows = (await db.execute(
        text(f"""
            SELECT id, 1.0 - (centroid <=> '{vec_str}'::vector) AS similarity
            FROM   clusters
            ORDER BY centroid <=> '{vec_str}'::vector
            LIMIT  1
        """)
    )).fetchall()

    if not ann_rows or float(ann_rows[0].similarity) < threshold:
        return SelfieMatchResult(matched=False, cluster_id=None, similarity=0.0, gallery=None)

    matched_cluster_id = str(ann_rows[0].id)
    similarity = float(ann_rows[0].similarity)

    # Reuse existing person_gallery endpoint — returns photos grouped by event
    gallery = await person_gallery(matched_cluster_id, db)

    return SelfieMatchResult(
        matched=True,
        cluster_id=matched_cluster_id,
        similarity=round(similarity, 4),
        gallery=gallery,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── EVENT UPLOAD STATUS (dashboard polling) ───────────────────────────────────

class UploadStatus(BaseModel):
    event_slug: str
    total: int
    pending: int        # queued, not yet picked up by worker
    processing: int     # worker currently running
    done: int           # extracted (succeeded or failed — no longer in queue)
    failed: int         # extraction failed
    faces_found: int    # total faces detected so far
    clusters_found: int # distinct people identified so far
    stage: str          # "uploading" | "extracting" | "clustering" | "done"


@app.get("/api/v1/events/{slug}/upload-status", response_model=UploadStatus)
async def upload_status(
    slug: str,
    db: AsyncSession = Depends(get_async_session),
):
    """
    Poll this endpoint every 3–5s while photos are being processed.
    Returns per-status photo counts + face/cluster counts so the dashboard
    can show a live progress bar.
    """
    event = await _get_event(slug, db)

    # Per-status counts in one query
    rows = (await db.execute(
        select(Photo.status, func.count(Photo.id).label("n"))
        .where(Photo.event_id == event.id)
        .group_by(Photo.status)
    )).all()

    counts: dict[str, int] = {r.status: r.n for r in rows}
    total      = sum(counts.values())
    pending    = counts.get("pending", 0)
    processing = counts.get("processing", 0)
    failed     = counts.get("failed", 0)
    done       = total - pending - processing  # includes extracted + failed

    faces_found = await db.scalar(
        select(func.sum(Photo.face_count)).where(Photo.event_id == event.id)
    ) or 0

    clusters_found = await db.scalar(
        select(func.count(distinct(Face.cluster_id)))
        .where(Face.event_id == event.id)
        .where(Face.cluster_id.isnot(None))
    ) or 0

    # Derive stage
    if total == 0:
        stage = "uploading"
    elif pending + processing > 0:
        stage = "extracting"
    elif clusters_found == 0:
        stage = "clustering"
    else:
        stage = "done"

    return UploadStatus(
        event_slug=slug,
        total=total,
        pending=pending,
        processing=processing,
        done=done,
        failed=failed,
        faces_found=int(faces_found),
        clusters_found=int(clusters_found),
        stage=stage,
    )
