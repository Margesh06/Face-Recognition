"""
Face extraction pipeline.

Responsibilities:
  1. Download photo from S3 (or accept raw bytes)
  2. Detect faces with InsightFace (ArcFace buffalo_l)
  3. Return normalised 512-dim embeddings + bounding boxes + confidence scores

Thread-safety: FaceApp is loaded once per process and re-used across requests.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from insightface.app import FaceAnalysis

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Model singleton (one per process) ────────────────────────────────────────

_face_app: Optional[FaceAnalysis] = None


def get_face_app() -> FaceAnalysis:
    global _face_app
    if _face_app is None:
        logger.info("Loading InsightFace model '%s' ...", settings.insightface_model)
        _face_app = FaceAnalysis(
            name=settings.insightface_model,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        s = settings.insightface_det_size
        _face_app.prepare(ctx_id=settings.insightface_ctx_id, det_size=(s, s))
        logger.info("InsightFace model ready.")
    return _face_app


# ── Result types ─────────────────────────────────────────────────────────────

@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]  # x, y, w, h  (relative 0-1)
    embedding: np.ndarray                    # shape (512,) float32, L2-normalised
    detection_score: float
    age_estimate: Optional[float] = None
    gender_estimate: Optional[str] = None
    face_crop_bytes: Optional[bytes] = None  # JPEG thumbnail of the face crop
    is_low_quality: bool = False             # blurry/dark — stored but excluded from clustering/centroid
    blur_score: float = 0.0
    brightness: float = 0.0


@dataclass
class ExtractionResult:
    photo_id: str
    faces: list[DetectedFace]
    image_width: int
    image_height: int
    error: Optional[str] = None


# ── Main extraction function ──────────────────────────────────────────────────

def extract_faces(image_bytes: bytes, photo_id: str) -> ExtractionResult:
    """
    Run face detection + embedding on raw image bytes.

    Returns an ExtractionResult.  On error the `faces` list is empty and
    `error` is set to a description string.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return ExtractionResult(photo_id=photo_id, faces=[], image_width=0,
                                    image_height=0, error="Could not decode image")

        h, w = img.shape[:2]

        # InsightFace expects BGR (cv2 default) — no conversion needed
        app = get_face_app()
        raw_faces = app.get(img)

        detected: list[DetectedFace] = []
        for face in raw_faces:
            score = float(face.det_score)
            if score < settings.face_detection_min_score:
                continue

            # Bounding box → normalised relative coords
            x1, y1, x2, y2 = face.bbox.astype(float)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            rel_x = x1 / w
            rel_y = y1 / h
            rel_w = (x2 - x1) / w
            rel_h = (y2 - y1) / h

            # ── Quality filters ───────────────────────────────────────────
            # Minimum face size — skip tiny detections (background clutter)
            face_w_px = x2 - x1
            face_h_px = y2 - y1
            if settings.face_min_size_px > 0 and (
                face_w_px < settings.face_min_size_px or face_h_px < settings.face_min_size_px
            ):
                logger.debug("Skipping tiny face (%.0fx%.0f px)", face_w_px, face_h_px)
                continue

            # Crop for quality checks (no margin yet)
            qx1, qy1 = max(0, int(x1)), max(0, int(y1))
            qx2, qy2 = min(w, int(x2)), min(h, int(y2))
            face_crop_raw = img[qy1:qy2, qx1:qx2]

            if face_crop_raw.size == 0:
                continue

            # Quality checks: blur + brightness
            gray = cv2.cvtColor(face_crop_raw, cv2.COLOR_BGR2GRAY)
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(cv2.mean(gray)[0])
            is_low_quality = (
                (settings.face_min_blur_score > 0 and blur_score < settings.face_min_blur_score)
                or (settings.face_min_brightness > 0 and brightness < settings.face_min_brightness)
            )
            if is_low_quality:
                logger.debug(
                    "Low-quality face (blur=%.1f, brightness=%.1f): will store but skip clustering",
                    blur_score, brightness,
                )
            # ─────────────────────────────────────────────────────────────

            # L2-normalise embedding for cosine similarity via dot product
            emb = face.normed_embedding.astype(np.float32)

            # Face crop for thumbnail
            margin = 20  # px
            cx1 = max(0, int(x1) - margin)
            cy1 = max(0, int(y1) - margin)
            cx2 = min(w, int(x2) + margin)
            cy2 = min(h, int(y2) + margin)
            crop = img[cy1:cy2, cx1:cx2]
            crop_resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            _, crop_bytes = cv2.imencode(".jpg", crop_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])

            age = float(face.age) if hasattr(face, "age") and face.age is not None else None
            gender = ("male" if face.gender == 1 else "female") if hasattr(face, "gender") and face.gender is not None else None

            detected.append(DetectedFace(
                bbox=(rel_x, rel_y, rel_w, rel_h),
                embedding=emb,
                detection_score=score,
                age_estimate=age,
                gender_estimate=gender,
                face_crop_bytes=bytes(crop_bytes),
                is_low_quality=is_low_quality,
                blur_score=blur_score,
                brightness=brightness,
            ))

        logger.info("photo=%s  found=%d  accepted=%d", photo_id, len(raw_faces), len(detected))
        return ExtractionResult(
            photo_id=photo_id,
            faces=detected,
            image_width=w,
            image_height=h,
        )

    except Exception as exc:
        logger.exception("Face extraction failed for photo %s", photo_id)
        return ExtractionResult(photo_id=photo_id, faces=[], image_width=0,
                                image_height=0, error=str(exc))


# ── Batch extraction (for bulk import of 8L photos) ──────────────────────────

def extract_faces_batch(
    items: list[tuple[str, bytes]],  # list of (photo_id, image_bytes)
) -> list[ExtractionResult]:
    """
    Process a batch of images.  Each image is run independently so a single
    corrupt file doesn't abort the batch.
    """
    results = []
    for photo_id, image_bytes in items:
        result = extract_faces(image_bytes, photo_id)
        results.append(result)
    return results
