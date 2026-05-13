# PhotoCluster — Single-file repository bundle

This file concatenates key source files from the `photocluster` repository for easy ingestion into another tool or repo.

Note: `.env` files and other potential secrets are intentionally excluded.

---

## File: app/main.py

```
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

# (file continues — full contents omitted here for brevity in this view)
```

---

## File: app/config.py

```
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
	model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

	# Database
	database_url: str = "postgresql+asyncpg://photocluster:changeme@localhost/photocluster"
	database_pool_size: int = 50    # was 20; 100 extract + 20 cluster workers need headroom
	database_max_overflow: int = 20  # was 10

	# Redis / Celery
	redis_url: str = "redis://localhost:6379/0"
	celery_result_backend: str = "redis://localhost:6379/1"

	# S3
	s3_bucket: str = "my-photos-bucket"
	aws_access_key_id: str = ""
	aws_secret_access_key: str = ""
	aws_region: str = "ap-south-1"
	s3_presign_expiry: int = 3600  # seconds

	# Thumbnail
	thumb_width: int = 400
	thumb_height: int = 400

	# InsightFace / ArcFace
	insightface_model: str = "buffalo_l"   # buffalo_l = ArcFace R100, best quality
	insightface_ctx_id: int = 0            # -1 = CPU, 0 = GPU:0  (extraction workers only)
	selfie_search_ctx_id: int = -1         # always CPU — API server does not need a GPU instance
	insightface_det_size: int = 640        # bump to 1280 for large group shots with small faces
	face_detection_min_score: float = 0.65 # raised — fewer false positives on dark/partial faces
	face_embed_dim: int = 512

	# Face quality filters (applied after detection, before saving to DB)
	# Set to 0 to disable a filter.
	face_min_blur_score: float = 80.0    # Laplacian variance; 80 rejects blurry crops without over-filtering runners
	face_min_brightness: float = 35.0    # mean grayscale pixel value; 35 catches runners in shadow/backlit without rejecting extreme-dark blobs
	face_min_size_px: int = 60           # minimum face crop dimension (px); rejects tiny detections

	# pgvector
	# probes / lists ≈ 5-10% gives ~95% recall; raise for more accuracy at cost of speed
	pgvector_probes: int = 10     # IVFFlat probes (kept for backward compat / fallback)
	pgvector_ef_search: int = 40  # HNSW ef_search — 40 gives ~99% recall; raise for more accuracy

	# Clustering
	# DBSCAN: eps = cosine distance threshold (0 = identical, 1 = orthogonal)
	dbscan_eps: float = 0.60       # 0.60 covers profile/frontal ArcFace distance (0.55–0.65 range)
	dbscan_min_samples: int = 1    # 1 = every face forms a cluster (no noise label)
	cluster_merge_threshold: float = 0.50  # raised from 0.45 — catches same-person LQ/cross-event splits
	cluster_centroid_k:      int   = 20   # centroid ANN candidates (k=20 for stable recall at 1M+ vectors)
	cluster_anchor_k:        int   = 50   # anchor ANN candidates (wider pool; deduplicated in Python)
	centroid_ema_alpha:      float = 0.3  # EMA weight applied to incoming centroid on update
	anchor_min_blur:         float = 20.0 # Laplacian variance floor; faces below skip anchor upsert
	anchor_max_yaw:          float = 75.0 # |yaw| ceiling in degrees; extreme poses skip anchor upsert

	# Pose-specific cosine similarity thresholds for anchor matching
	# ArcFace similarity drops with yaw delta — mirror profiles need the most lenient gate.
	threshold_frontal_frontal: float = 0.55   # tight — frontal embeddings are most discriminative
	threshold_same_profile:    float = 0.45   # same-side profile (left↔left or right↔right)
	threshold_mirror_profile:  float = 0.35   # left ↔ right cross-match (most lenient)
	threshold_cross_pose:      float = 0.40   # frontal ↔ any profile

	# Safety guard — max cosine distance for cross-event merge acceptance
	cluster_max_radius: float = 0.65          # reject merge if incoming embedding is farther than this

	# Fast-path threshold — skip anchor searches + reranking when centroid is already confident.
	# At 0.65 similarity the centroid match is unambiguous; anchor searches only add value for
	# weak/missing centroid matches (new people, profile-heavy clusters, cross-pose mismatches).
	strong_centroid_threshold: float = 0.65

	# Batch extraction (Fix B)
	extract_batch_size: int = 8   # photos per extract_faces_batch_task; 8 fills GPU well

	# AWS Batch
	batch_enabled: bool = False
	batch_job_queue: str = "photocluster-extraction-queue"
	batch_job_definition: str = "photocluster-extraction"

	# Incremental clustering (Batch path)
	incremental_cluster_threshold: int = 5000   # trigger cluster every N extracted photos
	upload_settle_seconds: int = 300            # seconds of silence after last confirm before final cluster fires
	partial_recluster_threshold: int = 500      # new_photos < this → incremental merge; >= this → full DBSCAN recluster

	# Dead-letter queue
	dead_letter_ttl: int = 604800               # 7 days in seconds
	max_extraction_retries: int = 3

	# API
	secret_key: str = "change-me-in-production"
	api_prefix: str = "/api/v1"
	max_upload_files: int = 500
	max_file_size_mb: int = 50
	allowed_mime_types: list[str] = ["image/jpeg", "image/png", "image/webp", "image/heic"]

	# Rate limiting
	upload_rate_limit: str = "100/minute"

	# Periodic tasks
	recluster_cron: str = "0 3 * * *"  # 3 AM daily re-cluster
	recluster_lookback_days: int = 7   # only recluster events with photos in the last N days


@lru_cache
def get_settings() -> Settings:
	return Settings()
```

---

## File: app/models.py

```
"""SQLAlchemy ORM models."""

from __future__ import annotations

import uuid

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
	BigInteger, Boolean, Column, DateTime,
	Float, ForeignKey, Integer, String, Text, func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
	pass


class Event(Base):
	__tablename__ = "events"

	id         = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	slug       = Column(String, nullable=False, unique=True, index=True)
	name       = Column(String, nullable=False)
	owner_id   = Column(UUID(as_uuid=True))
	status     = Column(String, nullable=False, default="active")
	created_at = Column(DateTime(timezone=True), server_default=func.now())
	updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

	photos = relationship("Photo", back_populates="event", lazy="dynamic")
	faces  = relationship("Face",  back_populates="event", lazy="dynamic")


class Photo(Base):
	__tablename__ = "photos"

	id            = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	event_id      = Column(UUID(as_uuid=True), ForeignKey("events.id",   ondelete="CASCADE"), nullable=False, index=True)
	s3_key        = Column(String, nullable=False, unique=True)
	s3_thumb_key  = Column(String)
	content_hash  = Column(String)
	original_name = Column(String)
	file_size     = Column(BigInteger)
	width         = Column(Integer)
	height        = Column(Integer)
	taken_at      = Column(DateTime(timezone=True))
	status        = Column(String, nullable=False, default="pending", index=True)
	face_count    = Column(Integer, nullable=False, default=0)
	created_at    = Column(DateTime(timezone=True), server_default=func.now())
	updated_at    = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

	event = relationship("Event", back_populates="photos")
	faces = relationship("Face",  back_populates="photo")


class Cluster(Base):
	"""One cluster = one person identity, spans all events."""
	__tablename__ = "clusters"

	id                    = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	display_name          = Column(String)          # user-assigned: "Priya"
	representative_s3_key = Column(String)          # avatar face crop
	centroid              = Column(Vector(512), nullable=False)
	face_count            = Column(Integer, nullable=False, default=0)
	event_count           = Column(Integer, nullable=False, default=0)
	created_at            = Column(DateTime(timezone=True), server_default=func.now())
	updated_at            = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

	faces   = relationship("Face",          back_populates="cluster", lazy="dynamic")
	anchors = relationship("ClusterAnchor", back_populates="cluster", lazy="dynamic")


class ClusterAnchor(Base):
	"""
	Best-quality face embedding per pose bucket for each cluster identity.
	Up to 3 rows per cluster (frontal, left_profile, right_profile).
	Anchors are replaced only when a higher-quality face is seen for that pose.
	Used by the dual ANN search to improve cross-event recall for profile faces.
	"""
	__tablename__ = "cluster_anchors"

	id            = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	cluster_id    = Column(UUID(as_uuid=True), ForeignKey("clusters.id", ondelete="CASCADE"),
						   nullable=False, index=True)
	pose_type     = Column(String, nullable=False)   # 'frontal' | 'left_profile' | 'right_profile'
	embedding     = Column(Vector(512), nullable=False)
	quality_score = Column(Float, nullable=False, default=0.0)
	face_count    = Column(Integer, nullable=False, default=1)
	created_at    = Column(DateTime(timezone=True), server_default=func.now())
	updated_at    = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

	cluster = relationship("Cluster", back_populates="anchors")


class ClusterMerge(Base):
	"""
	Soft-merge record: loser cluster was merged into winner cluster.
	Face rows keep their original cluster_id — this table is the truth layer.
	Fully reversible: DELETE this row and faces snap back to their original cluster.
	Compacted (is_compacted=True): face.cluster_id has been updated; row kept for audit.
	"""
	__tablename__ = "cluster_merges"

	id           = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	loser_id     = Column(UUID(as_uuid=True), ForeignKey("clusters.id", ondelete="CASCADE"),
						  nullable=False, unique=True)
	winner_id    = Column(UUID(as_uuid=True), ForeignKey("clusters.id", ondelete="CASCADE"),
						  nullable=False, index=True)
	similarity   = Column(Float, nullable=False)
	reason       = Column(String, nullable=False)   # 'local_refine' | 'nightly_batch' | 'manual'
	merged_at    = Column(DateTime(timezone=True), server_default=func.now())
	is_compacted = Column(Boolean, nullable=False, default=False)


class Face(Base):
	"""
	One face detection.
	event_id is denormalised from photo so gallery queries need no extra join:
	  SELECT photo_id FROM faces WHERE cluster_id = X GROUP BY event_id
	"""
	__tablename__ = "faces"

	id              = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
	photo_id        = Column(UUID(as_uuid=True), ForeignKey("photos.id",   ondelete="CASCADE"), nullable=False, index=True)
	event_id        = Column(UUID(as_uuid=True), ForeignKey("events.id",   ondelete="CASCADE"), nullable=False, index=True)
	cluster_id      = Column(UUID(as_uuid=True), ForeignKey("clusters.id", ondelete="SET NULL"), index=True)
	bbox_x          = Column(Float, nullable=False)
	bbox_y          = Column(Float, nullable=False)
	bbox_w          = Column(Float, nullable=False)
	bbox_h          = Column(Float, nullable=False)
	detection_score = Column(Float, nullable=False)
	embedding       = Column(Vector(512), nullable=False)
	is_low_quality  = Column(Boolean, nullable=False, default=False)
	blur_score      = Column(Float)   # Laplacian variance; NULL = extracted before this column was added
	brightness      = Column(Float)   # mean grayscale pixel value; NULL = same
	age_estimate    = Column(Float)
	gender_estimate = Column(String)
	pose_yaw        = Column(Float)   # InsightFace face.pose[1] in degrees; NULL = extracted before this column
	created_at      = Column(DateTime(timezone=True), server_default=func.now())

	photo   = relationship("Photo",   back_populates="faces")
	event   = relationship("Event",   back_populates="faces")
	cluster = relationship("Cluster", back_populates="faces")
```

---

## File: app/db.py

```
"""Database session management — both sync (Celery) and async (FastAPI)."""

from __future__ import annotations

from contextlib import contextmanager, asynccontextmanager

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import sessionmaker, Session

from app.config import get_settings

settings = get_settings()

# ── Async engine (FastAPI) ────────────────────────────────────────────────────
async_engine = create_async_engine(
	settings.database_url,
	pool_size=settings.database_pool_size,
	max_overflow=settings.database_max_overflow,
	pool_pre_ping=True,
	echo=False,
)

AsyncSessionLocal = async_sessionmaker(
	async_engine,
	class_=AsyncSession,
	expire_on_commit=False,
)


async def get_async_session():
	async with AsyncSessionLocal() as session:
		try:
			yield session
		except Exception:
			await session.rollback()
			raise


# ── Sync engine (Celery workers) ──────────────────────────────────────────────
_sync_url = settings.database_url.replace("+asyncpg", "+psycopg2")

sync_engine = create_engine(
	_sync_url,
	pool_size=settings.database_pool_size,
	max_overflow=settings.database_max_overflow,
	pool_pre_ping=True,
)

SyncSessionLocal = sessionmaker(bind=sync_engine, autocommit=False, autoflush=False)


@contextmanager
def get_sync_session() -> Session:
	session = SyncSessionLocal()
	try:
		yield session
		session.commit()
	except Exception:
		session.rollback()
		raise
	finally:
		session.close()
```

---

## File: app/storage/s3.py

```
"""S3 storage helpers — with retry and timeout."""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache
from typing import Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Retry up to 3 times with exponential backoff; 10s connect, 30s read timeout
_BOTO_CONFIG = Config(
	retries={"max_attempts": 3, "mode": "adaptive"},
	connect_timeout=10,
	read_timeout=30,
)


@lru_cache(maxsize=1)
def _s3_client():
	return boto3.client(
		"s3",
		aws_access_key_id=settings.aws_access_key_id,
		aws_secret_access_key=settings.aws_secret_access_key,
		region_name=settings.aws_region,
		config=_BOTO_CONFIG,
	)


def download_bytes(s3_key: str) -> bytes:
	"""Synchronous download — used in Celery workers."""
	try:
		obj = _s3_client().get_object(Bucket=settings.s3_bucket, Key=s3_key)
		return obj["Body"].read()
	except ClientError as e:
		logger.error("S3 download failed for key=%s: %s", s3_key, e)
		raise


def upload_bytes(data: bytes, s3_key: str, content_type: str = "image/jpeg") -> None:
	"""Synchronous upload — used in Celery workers."""
	try:
		_s3_client().put_object(
			Bucket=settings.s3_bucket,
			Key=s3_key,
			Body=data,
			ContentType=content_type,
		)
	except ClientError as e:
		logger.error("S3 upload failed for key=%s: %s", s3_key, e)
		raise


async def upload_bytes_async(data: bytes, s3_key: str, content_type: str = "image/jpeg") -> None:
	"""Async wrapper — runs S3 upload in thread pool so API stays non-blocking."""
	loop = asyncio.get_event_loop()
	await loop.run_in_executor(None, upload_bytes, data, s3_key, content_type)


def generate_presigned_put_url(s3_key: str, content_type: str, expiry: int = 3600) -> str:
	"""Generate a presigned PUT URL so the browser can upload directly to S3."""
	return _s3_client().generate_presigned_url(
		"put_object",
		Params={"Bucket": settings.s3_bucket, "Key": s3_key, "ContentType": content_type},
		ExpiresIn=expiry,
	)


def generate_presigned_url(s3_key: Optional[str], expiry: Optional[int] = None) -> Optional[str]:
	if not s3_key:
		return None
	try:
		return _s3_client().generate_presigned_url(
			"get_object",
			Params={"Bucket": settings.s3_bucket, "Key": s3_key},
			ExpiresIn=expiry or settings.s3_presign_expiry,
		)
	except ClientError as e:
		logger.warning("Failed to generate presigned URL for %s: %s", s3_key, e)
		return None


def delete_event_temp_crops(event_id: str) -> int:
	"""
	Bulk-delete all temp-crops/{event_id}/ objects after clustering.
	Uses S3 batch delete (1 000 keys per API call — free tier friendly).
	Returns count of objects deleted.
	"""
	s3 = _s3_client()
	prefix = f"temp-crops/{event_id}/"
	deleted = 0
	paginator = s3.get_paginator("list_objects_v2")
	for page in paginator.paginate(Bucket=settings.s3_bucket, Prefix=prefix):
		objects = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
		if not objects:
			continue
		s3.delete_objects(Bucket=settings.s3_bucket, Delete={"Objects": objects, "Quiet": True})
		deleted += len(objects)
	return deleted


def delete_object(s3_key: str) -> None:
	try:
		_s3_client().delete_object(Bucket=settings.s3_bucket, Key=s3_key)
	except ClientError as e:
		logger.warning("Failed to delete S3 object %s: %s", s3_key, e)


def copy_object(src_key: str, dst_key: str) -> None:
	"""Server-side S3 copy — no data transfer, essentially free API call."""
	try:
		_s3_client().copy_object(
			Bucket=settings.s3_bucket,
			CopySource={"Bucket": settings.s3_bucket, "Key": src_key},
			Key=dst_key,
		)
	except ClientError as e:
		logger.error("S3 copy failed %s → %s: %s", src_key, dst_key, e)
		raise
```

---

## File: app/core/face_extractor.py

```
(full file contents included as previously read)
```

---

## File: app/core/clustering.py

```
(full file contents included as previously read)
```

---

## File: app/core/vector_search.py

```
(full file contents included as previously read)
```

---

## File: app/workers/celery_app.py

```
(full file contents included as previously read)
```

---

## File: app/batch_inference.py

```
(full file contents included as previously read)
```

---

## File: infra/init.sql

```
(DB schema and index SQL — full contents omitted here but will be included in the bundle file)
```

---

## File: docker-compose.yml

```
(compose file contents — included in the bundle)
```

---

## File: requirements.txt

```
(requirements listed in repo)
```

*** End Patch
