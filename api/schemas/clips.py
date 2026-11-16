"""
api/schemas/clips.py

Editable clip schemas.

Provides request/response models for:
  - GET   /api/v1/jobs/{id}/clips
  - GET   /api/v1/clips/{clip_id}
  - PATCH /api/v1/clips/{clip_id}
  - POST  /api/v1/clips/{clip_id}/render
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


CaptionStyleName = Literal[
    "default", "tiktok", "youtube_shorts", "instagram", "instagram_reels", "none"
]
ProfileName = Literal["tiktok", "youtube_shorts", "instagram_reels", "master"]


class CropRequest(BaseModel):
    """Source-relative crop rectangle in pixels."""

    x: int = Field(0, ge=0)
    y: int = Field(0, ge=0)
    width: int = Field(..., ge=2, le=16384)
    height: int = Field(..., ge=2, le=16384)


class ClipEditRequest(BaseModel):
    """Editable fields for a persisted clip."""

    start_time: float | None = Field(None, ge=0.0)
    end_time: float | None = Field(None, gt=0.0)
    caption_text: str | None = Field(None, max_length=5000)
    caption_style: CaptionStyleName | None = None
    profile: ProfileName | None = None
    subtitle_offset: int | None = Field(
        None, ge=-500, le=500, description="Caption vertical offset in pixels"
    )
    font_size: int | None = Field(
        None, ge=8, le=200, description="Caption font size in points"
    )
    crop: CropRequest | None = None
    reset_crop: bool = False
    layout: Literal["auto", "fill", "fit_blur"] | None = Field(
        None, description="fill = crop to the frame; fit_blur = whole picture over a blurred background"
    )

    @model_validator(mode="after")
    def _validate_timing(self) -> "ClipEditRequest":
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.end_time <= self.start_time
        ):
            raise ValueError("end_time must be greater than start_time")
        return self


class ClipCandidateResponse(BaseModel):
    """A single editable clip candidate."""

    clip_id: str = Field(..., description="Unique clip identifier")
    video_id: str = Field("", description="Parent video identifier")
    rank: int = Field(..., description="Engagement rank (1 = best)")
    start_time: float = Field(..., description="Start time in seconds")
    end_time: float = Field(..., description="End time in seconds")
    duration_seconds: float = Field(..., description="Clip duration")
    engagement_score: float = Field(..., description="Predicted engagement score")
    transcript_excerpt: str | None = Field(None, description="Relevant transcript text")
    caption_text: str | None = Field(None, description="Caption copy burned into the render")
    caption_style: str | None = Field(None, description="Caption theme")
    profile: str | None = Field(None, description="Export profile")
    reasons: list[str] = Field(default_factory=list, description="Why this clip scored well")
    ranking_metadata: dict[str, Any] = Field(
        default_factory=dict, description="Detailed scoring dimensions"
    )
    edits: dict[str, Any] = Field(default_factory=dict, description="Persisted edit overrides")
    has_edits: bool = Field(False, description="Whether the clip differs from detection output")
    quality: dict[str, Any] | None = Field(
        None, description="Quality gate report of the last export (checks with ok/severity/detail)"
    )
    render_status: str = Field(
        "pending", description="pending, rendering, ready, stale, failed"
    )
    render_error: str | None = Field(None, description="Last render error")
    rendered_at: str | None = Field(None, description="Last successful render timestamp")
    updated_at: str | None = Field(None, description="Last edit timestamp")
    media_url: str | None = Field(None, description="Inline preview URL")
    download_url: str | None = Field(None, description="Download URL")


class ClipListQuery(BaseModel):
    """Query parameters for listing clip candidates."""

    min_score: float | None = Field(None, ge=0.0, le=1.0, description="Minimum engagement score")
    max_results: int = Field(50, ge=1, le=500, description="Max clips to return")


class ClipListResponse(BaseModel):
    """Response containing a list of clip candidates."""

    video_id: str = Field(..., description="Video identifier")
    clips: list[ClipCandidateResponse] = Field(default_factory=list)
    total: int = Field(0, description="Total clips found")
    ready_count: int = Field(0, description="Clips with a playable render")
    stale_count: int = Field(0, description="Clips edited since their last render")
    failed_count: int = Field(0, description="Clips whose last render failed")
    top_score: float = Field(0.0, description="Highest engagement score")


class ClipRenderResponse(BaseModel):
    """Response after scheduling a single-clip render."""

    clip_id: str
    render_status: str
    message: str
