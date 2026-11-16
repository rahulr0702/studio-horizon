"""
api/routers/artifacts.py

Artifact management endpoints.

Endpoints:
  GET /api/v1/jobs/{video_id}/artifacts  — List artifacts for a job
  GET /api/v1/artifacts/{artifact_id}    — Get artifact by ID (future)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies.ownership import get_owned_job
from api.schemas.artifacts import ArtifactListResponse
from infrastructure.database.models import MediaJob
from api.services.artifact_service import default_artifact_service

from ..versioning import v1_router

artifacts_router = v1_router(tags=["Artifacts"])


@artifacts_router.get(
    "/jobs/{video_id}/artifacts",
    response_model=ArtifactListResponse,
    summary="List artifacts for a job",
)
async def list_artifacts(
    video_id: str,
    job: MediaJob = Depends(get_owned_job),
) -> ArtifactListResponse:
    """
    Get all file artifacts produced by a processing job.

    Returns artifact metadata including type, path, size, and hash.
    Use the file path to access the actual artifact (local or cloud storage).

    Artifact types include:
      - normalized_video: The normalized video file
      - audio: Extracted audio track
      - thumbnail: Video thumbnail image
      - transcript_json: Full transcript in JSON format
      - transcript_srt: Subtitles in SRT format
      - transcript_vtt: Subtitles in WebVTT format
    """
    result = default_artifact_service.list_artifacts(video_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )
    return result
