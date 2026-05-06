from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql+asyncpg://photocluster:changeme@localhost/photocluster"
    database_pool_size: int = 20
    database_max_overflow: int = 10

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
    insightface_ctx_id: int = 0            # -1 = CPU, 0 = GPU:0
    insightface_det_size: int = 640        # bump to 1280 for large group shots with small faces
    face_detection_min_score: float = 0.65 # raised — fewer false positives on dark/partial faces
    face_embed_dim: int = 512

    # Face quality filters (applied after detection, before saving to DB)
    # Set to 0 to disable a filter.
    face_min_blur_score: float = 80.0    # Laplacian variance; 80 rejects blurry crops without over-filtering runners
    face_min_brightness: float = 55.0    # mean grayscale pixel value; rejects dark/night detections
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


@lru_cache
def get_settings() -> Settings:
    return Settings()
