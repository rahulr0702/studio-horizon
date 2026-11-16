"""services/rendering_engine/models.py

Pydantic v2 models for the Rendering Engine.

Rendering consumes refined clip boundaries (from Boundary Refinement)
and produces finished video clips.

Design:
  - RenderingLayer is the VIG contract stored in VideoBrain.
  - RenderedClip records per-clip execution details, output path, and
    encoding metadata for full traceability.
  - RenderJobState tracks lifecycle of a multi-clip render operation.
  - RenderProfile is the configuration for a single render invocation.
  - RenderStatistics aggregates execution metrics across all clips.
  - RenderResult is the top-level execution result.
  - RenderMetadata captures source video information for auditing.
  - RenderArtifacts summarizes all output files produced.

Future:
  - Captions, Smart Crop, Transitions, Watermarks are added as new
    fields on RenderedClip or new processing stages — no redesign needed.
  - Hardware encoders (NVENC, QSV, AMF, VideoToolbox) replace only the
    encoding profile, not the rendering pipeline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class RenderJobState(str, Enum):
    """Lifecycle states for a multi-clip render operation."""

    PENDING = "pending"
    PREPARING = "preparing"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        return self in (
            RenderJobState.COMPLETED,
            RenderJobState.FAILED,
            RenderJobState.PARTIAL,
            RenderJobState.CANCELLED,
        )

    @property
    def is_active(self) -> bool:
        return self in (
            RenderJobState.PREPARING,
            RenderJobState.RENDERING,
        )


class RenderProfile(BaseModel):
    """Configuration for a single render invocation.

    Controls output directory, encoding profile selection, overwrite
    behavior, and batch settings.
    """

    name: str = Field(default="default", description="Render profile name")
    output_directory: Optional[str] = Field(
        default=None, description="Output directory (None = auto)"
    )
    encoding_profile_name: str = Field(
        default="master", description="ExportProfile name for encoding"
    )
    overwrite_existing: bool = Field(
        default=False,
        description="Re-render clips that already have output files",
    )
    ffmpeg_bin: str = Field(default="ffmpeg")
    ffprobe_bin: str = Field(default="ffprobe")
    render_timeout: int = Field(default=600, ge=1)
    max_retries: int = Field(default=2, ge=0)
    retry_delay: float = Field(default=1.0, ge=0.0)


class RenderMetadata(BaseModel):
    """Source video metadata captured at render time."""

    source_path: str
    source_duration: float = Field(..., ge=0.0)
    source_size_bytes: int = Field(default=0, ge=0)
    source_width: Optional[int] = None
    source_height: Optional[int] = None
    source_codec: Optional[str] = None
    source_fps: Optional[float] = None
    has_video: bool = False
    has_audio: bool = False
    encoding_profile: str


class RenderedClip(BaseModel):
    """A single rendered clip with full execution details.

    Records every input, output, timing, encoding, and diagnostic detail
    for a single clip extraction. Enables full traceability from refined
    boundary to output file.

    candidate_id links back to the RefinedClip and onward to the
    original SelectedCandidate / ClipCandidate.
    """

    candidate_id: str
    video_id: str
    refined_start: float = Field(..., ge=0.0)
    refined_end: float = Field(..., ge=0.0)
    output_path: str
    output_size_bytes: int = Field(default=0, ge=0)
    output_duration: float = Field(default=0.0, ge=0.0)
    encoding_profile: str
    ffmpeg_command: str
    rendering_duration_ms: float = Field(default=0.0, ge=0.0)
    ffmpeg_duration_ms: float = Field(default=0.0, ge=0.0)
    success: bool
    warnings: list[str] = Field(default_factory=list)
    error: Optional[str] = None
    error_category: Optional[str] = None
    retries: int = Field(default=0, ge=0)
    had_subtitles: bool = False
    had_crop: bool = False
    caption_timing_source: str = Field(
        default="none",
        description="word_timestamps, text_estimate, or none",
    )
    caption_event_count: int = Field(default=0, ge=0)
    caption_warnings: list[str] = Field(default_factory=list)

    @property
    def refined_duration(self) -> float:
        return self.refined_end - self.refined_start

    @property
    def duration_delta(self) -> float:
        return self.output_duration - self.refined_duration

    @property
    def compression_ratio(self) -> Optional[float]:
        if self.refined_duration > 0:
            return self.output_size_bytes / self.refined_duration
        return None


class RenderStatistics(BaseModel):
    """Aggregated statistics across all rendered clips."""

    total_requested: int = 0
    total_rendered: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    total_duration_ms: float = 0.0
    total_output_bytes: int = 0
    total_rendering_duration_ms: float = 0.0
    average_rendering_duration_ms: float = 0.0
    average_output_bytes: float = 0.0
    success_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    output_directory: str = ""
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class RenderArtifacts(BaseModel):
    """Summary of all output files produced."""

    output_directory: str
    clip_count: int = 0
    total_size_bytes: int = 0
    clip_files: list[str] = Field(default_factory=list)


class RenderResult(BaseModel):
    """Top-level execution result for a render operation."""

    success: bool
    video_id: str
    total_rendered: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    duration_ms: float = 0.0
    rendered_clips: list[RenderedClip] = Field(default_factory=list)
    statistics: Optional[RenderStatistics] = None
    artifacts: Optional[RenderArtifacts] = None
    error: Optional[str] = None


class RenderingLayer(BaseModel):
    """Complete rendering output for one video — stored in the Video
    Intelligence Graph.

    Populated by RenderingEngine after boundary refinement.
    Consumers: API layer (final output URLs), analytics, export pipeline.

    This is Studio Horizon's FIRST execution module — it transforms
    intelligence into physical output files.
    """

    schema_version: int = Field(default=1, ge=1)
    video_id: str
    rendered_clips: list[RenderedClip] = Field(default_factory=list)
    statistics: Optional[RenderStatistics] = None
    artifacts: Optional[RenderArtifacts] = None
    engine_version: str = "1.0"
    elapsed_seconds: Optional[float] = Field(default=None, ge=0.0)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
