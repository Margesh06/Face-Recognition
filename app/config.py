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
    face_min_blur_score: float = 120.0   # raised from 80: fog/motion makes faces soft even when bright; 120 pushes foggy faces to LQ
    face_min_brightness: float = 65.0    # raised from 55: foggy-bright faces (55–64) still produce unreliable embeddings
    face_min_size_px: int = 60           # minimum face crop dimension (px); rejects tiny detections

    # pgvector
    # probes / lists ≈ 5-10% gives ~95% recall; raise for more accuracy at cost of speed
    pgvector_probes: int = 10     # IVFFlat probes (kept for backward compat / fallback)
    pgvector_ef_search: int = 40  # HNSW ef_search — 40 gives ~99% recall; raise for more accuracy

    # Clustering
    # DBSCAN: eps = cosine distance threshold (0 = identical, 1 = orthogonal)
    dbscan_eps: float = 0.38       # requires 62% similarity to group HQ faces — foggy runners score 0.45-0.57, 0.38 keeps them separate
    dbscan_min_samples: int = 1    # 1 = every face forms a cluster (no noise label)
    cluster_merge_threshold: float = 0.62  # requires 62% similarity for cross-event assignment — prevents fog false merges across events
    lq_assignment_threshold: float = 0.38  # cosine distance for Stage 3 LQ→cluster matching; 1-0.38=0.62 similarity
    lq_dbscan_eps: float = 0.38            # same as HQ eps: require 62% similarity for LQ Stage 4 grouping
    cluster_centroid_k:      int   = 20   # centroid ANN candidates (k=20 for stable recall at 1M+ vectors)
    cluster_anchor_k:        int   = 50   # anchor ANN candidates (wider pool; deduplicated in Python)
    centroid_ema_alpha:      float = 0.3  # EMA weight applied to incoming centroid on update
    anchor_min_blur:         float = 20.0 # Laplacian variance floor; faces below skip anchor upsert
    anchor_max_yaw:          float = 75.0 # |yaw| ceiling in degrees; extreme poses skip anchor upsert

    # Pose-specific cosine similarity thresholds for anchor matching
    # ArcFace similarity drops with yaw delta — mirror profiles need the most lenient gate.
    threshold_frontal_frontal: float = 0.65   # frontal most reliable; require 65% to prevent foggy cross-event merges
    threshold_same_profile:    float = 0.62   # same-side profile; raised to match frontal bar
    threshold_mirror_profile:  float = 0.55   # left↔right: was 0.48, primary source of false cross-event merges
    threshold_cross_pose:      float = 0.58   # frontal↔profile: tighten; unreliable for foggy faces

    # Similarity threshold for merging pending (same-batch) clusters within the same event.
    # Replaces the buggy `threshold * 0.90` formula which computed 34.2% (way too loose).
    # 60% required to merge two DBSCAN-separated groups back together within same event.
    same_event_merge_threshold: float = 0.60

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
