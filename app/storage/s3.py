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
