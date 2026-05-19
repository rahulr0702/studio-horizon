"""
api/schemas/clips.py

Clip candidate response schemas.

Provides response models for:
  - GET /api/v1/jobs/{id}/clips  — list clip candidates for a job
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ClipCandidateResponse(BaseModel):
    """A single clip candidate from the detection engine."""

    clip_id: str = Field(..., description="Unique clip identifier")
    rank: int = Field(..., description="Engagement rank (1 = best)")
    start_time: float = Field(..., description="Start time in seconds")
    end_time: float = Field(..., description="End time in seconds")
    engagement_score: float = Field(..., description="Predicted engagement score")
    transcript_excerpt: str | None = Field(None, description="Relevant transcript text")
    duration_seconds: float = Field(..., description="Clip duration")
    reasons: list[str] = Field(default_factory=list, description="Why this clip scored well")
    ranking_metadata: dict[str, Any] = Field(
        default_factory=dict, description="Detailed scoring dimensions"
    )


class ClipListQuery(BaseModel):
    """Query parameters for listing clip candidates."""

    min_score: float | None = Field(None, ge=0.0, le=1.0, description="Minimum engagement score")
    max_results: int = Field(50, ge=1, le=500, description="Max clips to return")


class ClipListResponse(BaseModel):
    """Response containing a list of clip candidates."""

    video_id: str = Field(..., description="Video identifier")
    clips: list[ClipCandidateResponse] = Field(default_factory=list)
    total: int = Field(0, description="Total clips found")
    top_score: float = Field(0.0, description="Highest engagement score")
