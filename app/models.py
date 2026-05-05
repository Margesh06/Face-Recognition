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

    faces = relationship("Face", back_populates="cluster", lazy="dynamic")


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
    created_at      = Column(DateTime(timezone=True), server_default=func.now())

    photo   = relationship("Photo",   back_populates="faces")
    event   = relationship("Event",   back_populates="faces")
    cluster = relationship("Cluster", back_populates="faces")
