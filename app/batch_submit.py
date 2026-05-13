"""boto3 helper to submit an AWS Batch face extraction job."""
from __future__ import annotations

import json
import logging

import boto3

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def submit_batch_extraction(
    photo_ids: list[str],
    event_id: str,
    job_index: int = 0,
) -> str:
    """Submit a Batch job; returns job_id."""
    batch = boto3.client("batch", region_name=settings.aws_region)
    response = batch.submit_job(
        jobName=f"photocluster-extract-{event_id[:8]}-{job_index}",
        jobQueue=settings.batch_job_queue,
        jobDefinition=settings.batch_job_definition,
        containerOverrides={
            "environment": [
                {"name": "PHOTO_IDS", "value": json.dumps(photo_ids)},
                {"name": "EVENT_ID",  "value": event_id},
            ]
        },
    )
    job_id = response["jobId"]
    logger.info(
        "Batch job submitted job_id=%s photos=%d event=%s",
        job_id, len(photo_ids), event_id,
    )
    return job_id
