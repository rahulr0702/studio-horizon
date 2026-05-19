"""
api/routers/clips.py

Clip candidate endpoints.

Endpoints:
  GET /api/v1/jobs/{video_id}/clips  — List clip candidates for a job
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from api.schemas.clips import ClipCandidateResponse, ClipListQuery, ClipListResponse
from infrastructure.database.repository import default_repository

from ..versioning import v1_router

clips_router = v1_router(tags=["Clips"])


@clips_router.get(
    "/jobs/{video_id}/clips",
    response_model=ClipListResponse,
    summary="List clip candidates for a job",
)
async def list_clips(
    video_id: str,
    min_score: float | None = None,
    max_results: int = 50,
) -> ClipListResponse:
    """
    Get detected clip candidates for a completed job.

    Query parameters:
      - min_score: Filter by minimum engagement score (0.0 to 1.0)
      - max_results: Max clips to return (max 500, default 50)

    Returns clips sorted by engagement score (highest first).
    """
    query = ClipListQuery(min_score=min_score, max_results=max_results)

    # Verify job exists
    job = default_repository.get_job(video_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job {video_id} not found",
        )

    records = default_repository.get_clip_candidates(video_id)

    clips = [
        ClipCandidateResponse(
            clip_id=r.clip_id,
            rank=r.rank,
            start_time=r.start_time,
            end_time=r.end_time,
            engagement_score=r.engagement_score,
            transcript_excerpt=r.transcript_excerpt,
            duration_seconds=r.duration_seconds or (r.end_time - r.start_time),
            reasons=[],
            ranking_metadata={},
        )
        for r in records
    ]

    # Filter by min_score
    if query.min_score is not None:
        clips = [c for c in clips if c.engagement_score >= query.min_score]

    # Sort by score descending, limit results
    clips.sort(key=lambda c: c.engagement_score, reverse=True)
    clips = clips[: query.max_results]

    top_score = clips[0].engagement_score if clips else 0.0

    return ClipListResponse(
        video_id=video_id,
        clips=clips,
        total=len(clips),
        top_score=top_score,
    )
