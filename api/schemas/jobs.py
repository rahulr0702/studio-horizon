"""
api/schemas/jobs.py

Job submission, status, upload, and product configuration schemas.

Provides request/response models for:
  - POST /api/v1/jobs              - submit a YouTube/local job
  - POST /api/v1/jobs/upload       - upload a video file
  - GET  /api/v1/jobs/{id}         - enriched job status
  - GET  /api/v1/jobs              - list jobs with filters
  - POST /api/v1/jobs/{id}/retry   - retry a failed/cancelled job
  - DELETE /api/v1/jobs/{id}       - cancel a job
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from infrastructure.config import default_infra_config as cfg


class JobState(str, Enum):
    """Canonical job states for the pipeline."""

    QUEUED = "queued"
    PROCESSING = "processing"
    DOWNLOADING = "downloading"
    NORMALIZING = "normalizing"
    TRANSCRIBING = "transcribing"
    ANALYZING = "analyzing"
    CLIP_DETECTING = "clip_detecting"
    RENDERING = "rendering"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class JobCreateRequest(BaseModel):
    """Request body for submitting a new job."""

    source_type: str = Field(
        ..., description="Source type: youtube or local"
    )
    source_url: str | None = Field(
        None, description="YouTube URL (required for source_type=youtube)"
    )
    local_file_path: str | None = Field(
        None, description="Local file path (required for source_type=local)"
    )
    title: str | None = Field(
        None, description="Optional display title for the job"
    )
    extract_audio: bool = Field(
        True, description="Extract WAV audio for transcription"
    )
    clip_count: int | None = Field(
        None, ge=1, description="How many clips to produce"
    )
    profile: str | None = Field(
        None, description="Export profile (tiktok, youtube_shorts, instagram_reels, master)"
    )
    caption_style: str | None = Field(
        None, description="Caption style (default, tiktok, youtube_shorts, instagram, none)"
    )
    direction: str | None = Field(
        None,
        max_length=500,
        description="Optional focus instruction (keyword-matched, not an LLM)",
    )

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        v_lower = v.lower()
        if v_lower not in ("youtube", "local"):
            raise ValueError("source_type must be 'youtube' or 'local'")
        return v_lower

    @field_validator("clip_count")
    @classmethod
    def validate_clip_count(cls, value: int | None) -> int | None:
        if value is not None and value > cfg.MAX_CLIP_COUNT:
            raise ValueError(
                f"clip_count must be between 1 and {cfg.MAX_CLIP_COUNT}; "
                "the detector does not silently reduce a larger request"
            )
        return value

    @model_validator(mode="after")
    def validate_source_fields(self) -> "JobCreateRequest":
        if self.source_type == "youtube" and not self.source_url:
            raise ValueError("source_url is required for youtube jobs")
        if self.source_type == "local" and not self.local_file_path:
            raise ValueError("local_file_path is required for local jobs")
        return self


class JobCreateResponse(BaseModel):
    """Response after submitting a new job."""

    job_id: str = Field(..., description="Deterministic video_id for the job")
    status: JobState = Field(JobState.QUEUED, description="Initial job state")
    message: str = Field("Job queued successfully", description="Human-readable message")
    api_url: str = Field(..., description="URL to poll job status")


class JobStageResponse(BaseModel):
    """One persisted pipeline stage."""

    key: str
    label: str
    status: str = Field("pending", description="pending, running, completed, failed, cancelled")
    progress: float = Field(0.0, ge=0.0, le=100.0)
    started_at: str | None = None
    finished_at: str | None = None
    detail: str | None = None
    error: str | None = None


class JobConfigResponse(BaseModel):
    """Persisted job configuration, plus real source metadata when known."""

    model_config = ConfigDict(extra="allow")

    clip_count: int = 5
    profile: str = "tiktok"
    caption_style: str = "tiktok"
    direction: str = ""
    extract_audio: bool = True
    source_width: int | None = None
    source_height: int | None = None
    clip_count_requested: int | None = None
    clip_count_available: int | None = None
    clip_count_note: str | None = None


class JobQueueResponse(BaseModel):
    """Where a job is in the processing queue."""

    state: str = Field(..., description="waiting | running | stopping (cancelled, stage finishing). Celery: position unknown (null)")
    position: int | None = Field(None, description="1-based position among waiting jobs")
    ahead: int | None = Field(None, description="Jobs that will start or are running before this one")
    workers: int | None = Field(None, description="Jobs processed at the same time")
    running: int | None = None
    waiting: int | None = None


class JobAttemptResponse(BaseModel):
    """How an earlier attempt of this job ended (kept across retries)."""

    attempt: int
    ended_status: str | None = None
    stage: str | None = None
    stage_label: str | None = None
    stage_error: str | None = None
    message: str | None = None
    failure_code: str | None = None
    progress: float | None = None
    ended_at: str | None = None
    recorded_at: str | None = None
    superseded_by: str | None = Field(None, description="retry | server_restart")


class JobStatusResponse(BaseModel):
    """Detailed, product-facing job status response."""

    video_id: str = Field(..., description="Deterministic video identifier")
    title: str | None = Field(None, description="Display title")
    status: JobState = Field(..., description="Current job state")
    progress: float = Field(0.0, ge=0.0, le=100.0, description="Persisted progress")
    current_stage: str | None = Field(None, description="Current pipeline stage key")
    source_type: str = Field(..., description="Source type")
    source_url: str | None = Field(None, description="Source URL or local path")
    error_message: str | None = Field(None, description="Error if failed")
    error_code: str | None = Field(
        None, description="Stable failure classification, when available"
    )
    error_recoverable: bool = Field(
        False, description="Whether the failed stage was classified as transient"
    )
    was_normalized: bool = Field(False, description="Whether media was normalized")
    duration_seconds: float | None = Field(None, description="Media duration")
    pipeline_duration_ms: float | None = Field(None, description="Total pipeline time")
    file_size_bytes: int | None = Field(None, description="Output file size")
    created_at: str | None = Field(None, description="Creation timestamp")
    updated_at: str | None = Field(None, description="Last update timestamp")
    stages: list[JobStageResponse] = Field(
        default_factory=list, description="Real persisted stage plan"
    )
    config: JobConfigResponse = Field(
        default_factory=JobConfigResponse, description="Job configuration"
    )
    artifact_count: int = Field(0, description="Number of registered artifacts")
    clip_count: int = Field(0, description="Number of detected clip candidates")
    rendered_count: int = Field(0, description="Clips with a ready render")
    failed_render_count: int = Field(0, description="Clips whose last render failed")
    thumbnail_url: str | None = Field(None, description="Source thumbnail URL")
    source_media_url: str | None = Field(None, description="Source video preview URL")
    transcript_url: str | None = Field(None, description="Transcript JSON URL")
    download_url: str | None = Field(None, description="ZIP download URL when clips are ready")
    can_cancel: bool = Field(False, description="Whether cancellation is allowed")
    can_retry: bool = Field(False, description="Whether retry is allowed")
    queue: JobQueueResponse | None = Field(None, description="Queue position while waiting or running")
    attempts: list[JobAttemptResponse] = Field(default_factory=list,
                                               description="Earlier attempts, oldest first")
    archived: bool = Field(
        False, description="Whether the project is hidden from the default list"
    )


class JobListQuery(BaseModel):
    """Query parameters for listing jobs."""

    status: JobState | None = Field(None, description="Filter by status")
    source_type: str | None = Field(None, description="Filter by source type")
    limit: int = Field(50, ge=1, le=500, description="Max results")
    offset: int = Field(0, ge=0, description="Result offset")
    include_archived: bool = Field(
        False, description="Include projects hidden from the dashboard"
    )


class JobListResponse(BaseModel):
    """Paginated list of jobs."""

    jobs: list[JobStatusResponse] = Field(default_factory=list)
    total: int = Field(0, description="Total matching jobs")
    limit: int = Field(50, description="Page size")
    offset: int = Field(0, description="Current offset")


class TranscriptSegmentResponse(BaseModel):
    """One transcript segment."""

    start: float
    end: float
    text: str
    confidence: float | None = None


class TranscriptResponse(BaseModel):
    """Full transcript for a job."""

    video_id: str
    language: str | None = None
    duration_seconds: float | None = None
    full_text: str = ""
    segments: list[TranscriptSegmentResponse] = Field(default_factory=list)
    segment_count: int = 0
    was_empty: bool = False


class ProfileResponse(BaseModel):
    """An implemented export profile."""

    name: str
    label: str
    width: int
    height: int
    fps: float
    description: str


class CaptionStyleResponse(BaseModel):
    """An implemented caption theme."""

    name: str
    label: str
    description: str


class CapabilitiesResponse(BaseModel):
    """Runtime capabilities. Only implemented options are advertised."""

    app_name: str
    tagline: str
    version: str
    task_mode: str
    ffmpeg_available: bool
    youtube_available: bool
    transcription_engine: str
    llm_configured: bool
    direction_mode: str = Field(
        "keyword", description="How focus instructions are interpreted"
    )
    max_upload_size_mb: int
    allowed_extensions: list[str]
    default_clip_count: int
    max_clip_count: int
    min_clip_seconds: float
    max_clip_seconds: float
    profiles: list[ProfileResponse] = Field(default_factory=list)
    caption_styles: list[CaptionStyleResponse] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ClipRenderAcceptedResponse(BaseModel):
    """Response after scheduling a single-clip re-render."""

    clip_id: str
    render_status: str
    message: str
