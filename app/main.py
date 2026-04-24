"""
FastAPI application — simplified for user-level clustering.

Key endpoints:

  POST /api/v1/events/{slug}/photos
       Upload photos. Triggers face extraction → clustering automatically.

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

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import select, func, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import get_async_session
from app.models import Cluster, Event, Face, Photo
from app.storage.s3 import generate_presigned_url, upload_bytes_async
from app.workers.celery_app import cluster_and_assign_task, extract_faces_task
from app.core.face_extractor import extract_faces, get_face_app
from app.core.clustering import GlobalClusterMatcher

logger = logging.getLogger(__name__)
settings = get_settings()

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
    photo_ids: list[str]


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


async def _photo_to_out(photo: Photo, event_slug: str, db: AsyncSession) -> PhotoOut:
    cluster_ids = (await db.execute(
        select(Face.cluster_id)
        .where(Face.photo_id == photo.id)
        .where(Face.cluster_id.isnot(None))
        .distinct()
    )).scalars().all()

    return PhotoOut(
        id=str(photo.id),
        event_slug=event_slug,
        thumb_url=generate_presigned_url(photo.s3_thumb_key),
        original_url=generate_presigned_url(photo.s3_key),
        width=photo.width,
        height=photo.height,
        face_count=photo.face_count,
        taken_at=photo.taken_at,
        cluster_ids=[str(c) for c in cluster_ids if c],
    )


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

    for file in files:
        ct = file.content_type or "image/jpeg"
        if ct not in settings.allowed_mime_types:
            continue
        data = await file.read()
        if len(data) > settings.max_file_size_mb * 1024 * 1024:
            continue

        h = hashlib.sha256(data).hexdigest()
        ext = (file.filename or "photo.jpg").rsplit(".", 1)[-1].lower()
        photo_id = str(uuid.uuid4())
        s3_key = f"events/{slug}/{h[:2]}/{h[2:4]}/{photo_id}.{ext}"

        photo = Photo(
            id=uuid.UUID(photo_id),
            event_id=event.id,
            s3_key=s3_key,
            original_name=file.filename,
            file_size=len(data),
            status="pending",
        )
        db.add(photo)
        photo_ids.append(photo_id)
        upload_coros.append(upload_bytes_async(data, s3_key, ct))

    await db.commit()
    await asyncio.gather(*upload_coros, return_exceptions=True)

    for pid in photo_ids:
        extract_faces_task.apply_async(args=[pid], queue="extract")

    return UploadResponse(event_slug=slug, uploaded=len(photo_ids),
                          queued=len(photo_ids), photo_ids=photo_ids)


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

    items = [await _photo_to_out(p, slug, db) for p in photos]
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

    rows = (await db.execute(
        select(Cluster, func.count(Face.photo_id.distinct()).label("event_photo_count"))
        .join(Face, Face.cluster_id == Cluster.id)
        .where(Face.event_id == event.id)
        .group_by(Cluster.id)
        .order_by(func.count(Face.photo_id.distinct()).desc())
    )).all()

    return [
        ClusterOut(
            id=str(r.Cluster.id),
            display_name=r.Cluster.display_name,
            avatar_url=generate_presigned_url(r.Cluster.representative_s3_key),
            face_count=r.event_photo_count,
            event_count=r.Cluster.event_count,
        )
        for r in rows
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

    cluster = await db.get(Cluster, cid)
    if not cluster:
        raise HTTPException(404, "Cluster not found")

    # All events this person appears in
    event_ids = (await db.execute(
        select(Face.event_id)
        .where(Face.cluster_id == cid)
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
        # Distinct photos where this person appears, in this event
        photo_ids = (await db.execute(
            select(Face.photo_id)
            .where(Face.cluster_id == cid)
            .where(Face.event_id == event.id)
            .distinct()
        )).scalars().all()

        photos = (await db.execute(
            select(Photo)
            .where(Photo.id.in_(photo_ids))
            .order_by(Photo.taken_at.asc().nulls_last(), Photo.created_at.asc())
        )).scalars().all()

        photo_outs = []
        for p in photos:
            # Other clusters (people) in the same photo
            other_clusters = (await db.execute(
                select(Face.cluster_id)
                .where(Face.photo_id == p.id)
                .where(Face.cluster_id.isnot(None))
                .distinct()
            )).scalars().all()

            photo_outs.append(PhotoOut(
                id=str(p.id),
                event_slug=event.slug,
                thumb_url=generate_presigned_url(p.s3_thumb_key),
                original_url=generate_presigned_url(p.s3_key),
                width=p.width,
                height=p.height,
                face_count=p.face_count,
                taken_at=p.taken_at,
                cluster_ids=[str(c) for c in other_clusters if c],
            ))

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

    event = await _get_event(slug, db)

    photo_ids = (await db.execute(
        select(Face.photo_id)
        .where(Face.cluster_id == cid)
        .where(Face.event_id == event.id)
        .distinct()
    )).scalars().all()

    photos = (await db.execute(
        select(Photo)
        .where(Photo.id.in_(photo_ids))
        .order_by(Photo.taken_at.asc().nulls_last())
    )).scalars().all()

    return [await _photo_to_out(p, slug, db) for p in photos]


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

    # InsightFace is CPU-bound — run in thread pool so API stays non-blocking
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, extract_faces, data, "selfie")

    if result.error:
        raise HTTPException(422, f"Could not process image: {result.error}")
    if not result.faces:
        raise HTTPException(422, "No face detected. Please upload a clear photo of your face.")

    # Pick the highest-confidence face from the selfie
    best_face = max(result.faces, key=lambda f: f.detection_score)

    # Load all cluster centroids and find the nearest one
    import numpy as np
    cluster_rows = (await db.execute(
        select(Cluster.id, Cluster.centroid)
        .where(Cluster.centroid.isnot(None))
    )).all()

    if not cluster_rows:
        return SelfieMatchResult(matched=False, cluster_id=None, similarity=0.0, gallery=None)

    matcher = GlobalClusterMatcher()
    matcher.load([(str(r.id), np.array(r.centroid, dtype=np.float32)) for r in cluster_rows])

    match = matcher.find_nearest(best_face.embedding)
    if not match:
        return SelfieMatchResult(matched=False, cluster_id=None, similarity=0.0, gallery=None)

    matched_cluster_id, similarity = match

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


# ── FACE COMPARISON — debug tool ──────────────────────────────────────────────

class FaceCompareResult(BaseModel):
    similarity: float          # cosine similarity, 0–1 (higher = more similar)
    distance: float            # cosine distance = 1 - similarity
    same_person: bool          # True if distance < cluster_merge_threshold
    face_a: dict
    face_b: dict


def _extract_for_compare(image_bytes: bytes, label: str):
    """
    Like extract_faces but more permissive:
    - Upscales tiny images (< 256px) so InsightFace can re-detect a face crop
    - Lowers detection score threshold to 0.30 (vs 0.70 in normal pipeline)
    """
    import cv2 as _cv2
    import numpy as _np
    from insightface.app import FaceAnalysis as _FA

    nparr = _np.frombuffer(image_bytes, _np.uint8)
    img = _cv2.imdecode(nparr, _cv2.IMREAD_COLOR)
    if img is None:
        return None, "Could not decode image"

    h, w = img.shape[:2]

    # Upscale if the image is a small face crop (e.g. 160x160 avatar)
    if max(h, w) < 256:
        scale = 256 / max(h, w)
        img = _cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=_cv2.INTER_CUBIC)
        h, w = img.shape[:2]

    app = get_face_app()
    raw_faces = app.get(img)

    # Accept any face above 0.30 score (permissive, just for comparison)
    MIN_SCORE = 0.30
    faces = [f for f in raw_faces if float(f.det_score) >= MIN_SCORE]

    if not faces:
        # Last resort: return raw_faces ignoring score if at least one was found
        faces = raw_faces

    if not faces:
        return None, "No face detected"

    best = max(faces, key=lambda f: float(f.det_score))
    emb = best.normed_embedding.astype(_np.float32)

    age = float(best.age) if hasattr(best, "age") and best.age is not None else None
    gender = ("male" if best.gender == 1 else "female") if hasattr(best, "gender") and best.gender is not None else None

    x1, y1, x2, y2 = best.bbox.astype(float)
    bbox = (max(0, x1/w), max(0, y1/h), min(1, (x2-x1)/w), min(1, (y2-y1)/h))

    return {
        "embedding": emb,
        "detection_score": round(float(best.det_score), 3),
        "bbox": bbox,
        "age_estimate": age,
        "gender_estimate": gender,
        "faces_detected": len(raw_faces),
    }, None


@app.post("/api/v1/debug/compare-faces", response_model=FaceCompareResult)
async def compare_faces(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
):
    """
    Upload two images → extract best face from each → return cosine similarity.
    Used to debug side-face / front-face merge issues.
    """
    import numpy as np

    data_a = await file_a.read()
    data_b = await file_b.read()

    loop = asyncio.get_event_loop()
    (face_a_info, err_a), (face_b_info, err_b) = await asyncio.gather(
        loop.run_in_executor(None, _extract_for_compare, data_a, "compare_a"),
        loop.run_in_executor(None, _extract_for_compare, data_b, "compare_b"),
    )

    if err_a or face_a_info is None:
        raise HTTPException(422, f"Image A: {err_a or 'No face detected'}")
    if err_b or face_b_info is None:
        raise HTTPException(422, f"Image B: {err_b or 'No face detected'}")

    emb_a = face_a_info["embedding"]
    emb_b = face_b_info["embedding"]

    # Cosine similarity (embeddings are already L2-normalised by InsightFace)
    similarity = float(np.dot(emb_a, emb_b))
    similarity = max(-1.0, min(1.0, similarity))  # clamp
    distance = 1.0 - similarity

    return FaceCompareResult(
        similarity=round(similarity, 4),
        distance=round(distance, 4),
        same_person=distance < settings.cluster_merge_threshold,
        face_a={
            "detection_score": face_a_info["detection_score"],
            "bbox": face_a_info["bbox"],
            "age_estimate": face_a_info["age_estimate"],
            "gender_estimate": face_a_info["gender_estimate"],
            "faces_detected": face_a_info["faces_detected"],
        },
        face_b={
            "detection_score": face_b_info["detection_score"],
            "bbox": face_b_info["bbox"],
            "age_estimate": face_b_info["age_estimate"],
            "gender_estimate": face_b_info["gender_estimate"],
            "faces_detected": face_b_info["faces_detected"],
        },
    )
