"""
api/routers/jobs.py

Job management endpoints.

Endpoints:
  POST   /api/v1/jobs              — Submit a new processing job
  GET    /api/v1/jobs              — List all jobs (with filters)
  GET    /api/v1/jobs/{video_id}   — Get job status
  DELETE /api/v1/jobs/{video_id}   — Cancel a job
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies.repository import get_job_tracker
from api.schemas.jobs import (
    JobCreateRequest,
    JobCreateResponse,
    JobListQuery,
    JobListResponse,
    JobStatusResponse,
)
from api.services.job_service import default_job_service
from api.services.submission_service import default_submission_service
from infrastructure.lifecycle.job_tracker import JobTracker

from ..versioning import v1_router

jobs_router = v1_router(tags=["Jobs"])


@jobs_router.post(
    "/jobs",
    response_model=JobCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit a new processing job",
)
async def submit_job(
    request: JobCreateRequest,
) -> JobCreateResponse:
    """
    Submit a new media processing job.

    Accepts YouTube URLs or local file paths.
    Returns immediately with a job_id — processing happens asynchronously.

    For YouTube sources:
      ```json
      {"source_type": "youtube", "source_url": "https://youtu.be/..."}
      ```

    For local files:
      ```json
      {"source_type": "local", "local_file_path": "/path/to/video.mp4"}
      ```
    """
    if request.source_type == "youtube":
        return default_submission_service.submit_youtube(
            url=request.source_url,
            extract_audio=request.extract_audio,
        )
    else:
        return default_submission_service.submit_local(
            file_path=request.local_file_path,
            extract_audio=request.extract_audio,
        )


@jobs_router.get(
    "/jobs",
    response_model=JobListResponse,
    summary="List all jobs",
)
async def list_jobs(
    status: str | None = None,
    source_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> JobListResponse:
    """
    List jobs with optional status and source_type filters.

    Query parameters:
      - status: Filter by job status (queued, processing, completed, etc.)
      - source_type: Filter by source (youtube, local)
      - limit: Max results (max 500, default 50)
      - offset: Pagination offset
    """
    query = JobListQuery(
        status=status,
        source_type=source_type,
        limit=limit,
        offset=offset,
    )
    return default_job_service.list_jobs(query)


@jobs_router.get(
    "/jobs/{video_id}",
    response_model=JobStatusResponse,
    summary="Get job status by video ID",
)
async def get_job_status(
    video_id: str,
) -> JobStatusResponse:
    """
    Get the full status of a processing job.

    Returns:
      - Current job state
      - Source metadata
      - Pipeline metrics
      - Artifact and clip counts
    """
    result = default_job_service.get_job_status(video_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result


@jobs_router.delete(
    "/jobs/{video_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel a queued/processing job",
)
async def cancel_job(
    video_id: str,
) -> None:
    """
    Cancel a job that is in queued or processing state.

    Returns 204 on success, 404 if job not found,
    409 if job cannot be cancelled (already completed/failed).
    """
    cancelled = default_job_service.cancel_job(video_id)
    if cancelled is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    if not cancelled:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job {video_id} cannot be cancelled (current state does not allow cancellation)",
        )
