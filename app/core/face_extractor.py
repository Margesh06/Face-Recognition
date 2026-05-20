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

# ── Model singletons (one per process) ───────────────────────────────────────

_face_app: Optional[FaceAnalysis] = None
_face_app_cpu: Optional[FaceAnalysis] = None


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


def get_face_app_cpu() -> FaceAnalysis:
    """CPU-only singleton used for selfie search — API server needs no GPU."""
    global _face_app_cpu
    if _face_app_cpu is None:
        logger.info("Loading InsightFace model '%s' (CPU) ...", settings.insightface_model)
        _face_app_cpu = FaceAnalysis(
            name=settings.insightface_model,
            providers=["CPUExecutionProvider"],
        )
        s = settings.insightface_det_size
        _face_app_cpu.prepare(ctx_id=settings.selfie_search_ctx_id, det_size=(s, s))
        logger.info("InsightFace CPU model ready.")
    return _face_app_cpu


# ── Result types ─────────────────────────────────────────────────────────────

@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]  # x, y, w, h  (relative 0-1)
    embedding: np.ndarray                    # shape (512,) float32, L2-normalised
    detection_score: float
    age_estimate: Optional[float] = None
    gender_estimate: Optional[str] = None
    is_low_quality: bool = False             # blurry/dark — stored but excluded from clustering/centroid
    blur_score: float = 0.0
    brightness: float = 0.0
    pose_yaw: Optional[float] = None        # InsightFace face.pose[1]; degrees; 0=frontal, >45=profile
    face_crop_bytes: Optional[bytes] = None  # 160×160 JPEG crop — uploaded to temp-crops/ during extraction


@dataclass
class ExtractionResult:
    photo_id: str
    faces: list[DetectedFace]
    image_width: int
    image_height: int
    error: Optional[str] = None


# ── Main extraction function ──────────────────────────────────────────────────

def _run_extraction(fa: FaceAnalysis, image_bytes: bytes, photo_id: str, min_score: float | None = None, min_size_px: int | None = None) -> ExtractionResult:
    """
    Core extraction logic. Accepts an explicit FaceAnalysis instance so both
    GPU (extraction workers) and CPU (selfie search) paths share the same code.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return ExtractionResult(photo_id=photo_id, faces=[], image_width=0,
                                    image_height=0, error="Could not decode image")

        h, w = img.shape[:2]

        raw_faces = fa.get(img)

        detected: list[DetectedFace] = []
        _min_score = min_score if min_score is not None else settings.face_detection_min_score
        for face in raw_faces:
            score = float(face.det_score)
            if score < _min_score:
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
            _min_size = min_size_px if min_size_px is not None else settings.face_min_size_px
            if _min_size > 0 and (
                face_w_px < _min_size or face_h_px < _min_size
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

            # 160×160 face crop with margin — saved to temp-crops/ on S3 during extraction.
            # At clustering time, S3 copy_object promotes the best face crop to avatars/
            # without any re-download of the original photo.
            margin = 20
            cx1 = max(0, int(x1) - margin)
            cy1 = max(0, int(y1) - margin)
            cx2 = min(w, int(x2) + margin)
            cy2 = min(h, int(y2) + margin)
            crop = img[cy1:cy2, cx1:cx2]
            crop_resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            _, crop_bytes_arr = cv2.imencode(".jpg", crop_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            face_crop_bytes = bytes(crop_bytes_arr)

            # L2-normalise embedding for cosine similarity via dot product
            emb = face.normed_embedding.astype(np.float32)

            age = float(face.age) if hasattr(face, "age") and face.age is not None else None
            gender = ("male" if face.gender == 1 else "female") if hasattr(face, "gender") and face.gender is not None else None
            pose_yaw: Optional[float] = None
            if hasattr(face, "pose") and face.pose is not None:
                try:
                    pose_yaw = float(face.pose[1])   # InsightFace returns [pitch, yaw, roll]
                except (IndexError, TypeError):
                    pose_yaw = None

            detected.append(DetectedFace(
                bbox=(rel_x, rel_y, rel_w, rel_h),
                embedding=emb,
                detection_score=score,
                age_estimate=age,
                gender_estimate=gender,
                is_low_quality=is_low_quality,
                blur_score=blur_score,
                brightness=brightness,
                pose_yaw=pose_yaw,
                face_crop_bytes=face_crop_bytes,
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


def extract_faces(image_bytes: bytes, photo_id: str) -> ExtractionResult:
    """GPU extraction — used by Celery extract workers."""
    return _run_extraction(get_face_app(), image_bytes, photo_id)


def extract_faces_cpu(image_bytes: bytes, photo_id: str, min_score: float | None = None, min_size_px: int | None = None) -> ExtractionResult:
    """CPU extraction — used by the selfie search endpoint (API needs no GPU)."""
    return _run_extraction(get_face_app_cpu(), image_bytes, photo_id, min_score=min_score, min_size_px=min_size_px)


# ── Batch extraction ──────────────────────────────────────────────────────────

def extract_faces_batch(
    items: list[tuple[str, bytes]],  # list of (photo_id, image_bytes)
) -> list[ExtractionResult]:
    """Sequential fallback — used when batch GPU inference is unavailable."""
    results = []
    for photo_id, image_bytes in items:
        result = extract_faces(image_bytes, photo_id)
        results.append(result)
    return results


def extract_faces_batch_optimized(
    items: list[tuple[str, bytes]],
) -> list[ExtractionResult]:
    """
    GPU-batched extraction: detect per image, then run ArcFace recognition in a
    single ONNX session.run() call across ALL faces in the batch.

    Speedup: ~8-20x GPU utilisation vs one-at-a-time calls.  Falls back to
    sequential if InsightFace internals are unavailable.
    """
    try:
        return _extract_faces_batch_gpu(items)
    except Exception as exc:
        logger.warning("Batch GPU inference failed, falling back to sequential: %s", exc)
        return extract_faces_batch(items)


def _extract_faces_batch_gpu(
    items: list[tuple[str, bytes]],
) -> list[ExtractionResult]:
    """
    Internal: GPU-batched path.  Steps:
      1. Detect faces in each image via det_model.detect() (sequential, fast)
      2. Apply quality filters, compute 160×160 face crops
      3. Align all face crops at rec_model.input_size (112×112) for ArcFace
      4. Run ONE rec_model.get_feat(all_aligned) ONNX call → all embeddings
      5. Reassemble per-image results
    """
    from insightface.utils import face_align as insightface_align

    face_app = get_face_app()
    det_model = face_app.det_model
    rec_model = face_app.models.get("recognition")

    if rec_model is None:
        return extract_faces_batch(items)

    rec_input_size = rec_model.input_size[0]  # 112 for buffalo_l

    # ── Phase 1: decode + detect ──────────────────────────────────────────
    decoded: list[tuple[str, Optional[np.ndarray]]] = []
    for photo_id, image_bytes in items:
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        decoded.append((photo_id, img))

    per_image_faces: list[list[dict]] = []
    all_rec_crops: list = []  # aligned 112×112 BGR crops for ArcFace batch call

    for img_idx, (photo_id, img) in enumerate(decoded):
        if img is None:
            per_image_faces.append([])
            continue

        h, w = img.shape[:2]
        try:
            bboxes, kpss = det_model.detect(img, max_num=0, metric="default")
        except Exception as e:
            logger.warning("Detection failed for photo %s: %s", photo_id, e)
            per_image_faces.append([])
            continue

        if bboxes is None or len(bboxes) == 0:
            per_image_faces.append([])
            continue

        faces_this_image: list[dict] = []
        for i in range(bboxes.shape[0]):
            score = float(bboxes[i, 4])
            if score < settings.face_detection_min_score:
                continue

            x1 = max(0.0, float(bboxes[i, 0]))
            y1 = max(0.0, float(bboxes[i, 1]))
            x2 = min(float(w), float(bboxes[i, 2]))
            y2 = min(float(h), float(bboxes[i, 3]))

            face_w_px = x2 - x1
            face_h_px = y2 - y1
            if settings.face_min_size_px > 0 and (
                face_w_px < settings.face_min_size_px
                or face_h_px < settings.face_min_size_px
            ):
                continue

            qx1, qy1 = max(0, int(x1)), max(0, int(y1))
            qx2, qy2 = min(w, int(x2)), min(h, int(y2))
            face_crop_raw = img[qy1:qy2, qx1:qx2]
            if face_crop_raw.size == 0:
                continue

            gray = cv2.cvtColor(face_crop_raw, cv2.COLOR_BGR2GRAY)
            blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(cv2.mean(gray)[0])
            is_low_quality = (
                (settings.face_min_blur_score > 0 and blur_score < settings.face_min_blur_score)
                or (settings.face_min_brightness > 0 and brightness < settings.face_min_brightness)
            )

            # 160×160 crop for temp-crops/
            margin = 20
            cx1 = max(0, int(x1) - margin)
            cy1 = max(0, int(y1) - margin)
            cx2 = min(w, int(x2) + margin)
            cy2 = min(h, int(y2) + margin)
            crop = img[cy1:cy2, cx1:cx2]
            crop_resized = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
            _, crop_bytes_arr = cv2.imencode(".jpg", crop_resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            face_crop_bytes = bytes(crop_bytes_arr)

            # Align for ArcFace batch call
            kps = kpss[i]
            rec_aligned = insightface_align.norm_crop(img, landmark=kps, image_size=rec_input_size)
            rec_idx = len(all_rec_crops)
            all_rec_crops.append(rec_aligned)

            faces_this_image.append({
                "bbox": (x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h),
                "score": score,
                "blur_score": blur_score,
                "brightness": brightness,
                "is_low_quality": is_low_quality,
                "face_crop_bytes": face_crop_bytes,
                "rec_idx": rec_idx,
            })

        per_image_faces.append(faces_this_image)

    # ── Phase 2: single ONNX call for ALL faces ───────────────────────────
    if not all_rec_crops:
        return [
            ExtractionResult(
                photo_id=photo_id,
                faces=[],
                image_width=int(img.shape[1]) if img is not None else 0,
                image_height=int(img.shape[0]) if img is not None else 0,
                error=None if img is not None else "Could not decode image",
            )
            for photo_id, img in decoded
        ]

    # get_feat accepts a list of aligned crops → returns ndarray (N, 512)
    all_embeddings = rec_model.get_feat(all_rec_crops)

    # ── Phase 3: assemble results per image ───────────────────────────────
    results: list[ExtractionResult] = []
    for img_idx, (photo_id, img) in enumerate(decoded):
        if img is None:
            results.append(ExtractionResult(
                photo_id=photo_id, faces=[], image_width=0, image_height=0,
                error="Could not decode image",
            ))
            continue

        h, w = img.shape[:2]
        detected: list[DetectedFace] = []

        for face_data in per_image_faces[img_idx]:
            rec_idx = face_data["rec_idx"]
            emb = np.array(all_embeddings[rec_idx], dtype=np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm  # ensure L2-normalised

            detected.append(DetectedFace(
                bbox=face_data["bbox"],
                embedding=emb,
                detection_score=face_data["score"],
                is_low_quality=face_data["is_low_quality"],
                blur_score=face_data["blur_score"],
                brightness=face_data["brightness"],
                face_crop_bytes=face_data["face_crop_bytes"],
                # age/gender/pose_yaw skipped in batch mode — not used by clustering
            ))

        logger.info(
            "batch photo=%s  found=%d  accepted=%d",
            photo_id, len(per_image_faces[img_idx]), len(detected),
        )
        results.append(ExtractionResult(
            photo_id=photo_id, faces=detected,
            image_width=img.shape[1], image_height=img.shape[0],
        ))

    return results
