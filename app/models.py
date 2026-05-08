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
