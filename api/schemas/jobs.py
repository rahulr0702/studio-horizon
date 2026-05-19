"""
api/schemas/jobs.py

Job submission and status schemas.

Provides request/response models for:
  - POST /api/v1/jobs          — submit a new job
  - GET  /api/v1/jobs/{id}     — get job status
  - GET  /api/v1/jobs          — list jobs with filters
  - DELETE /api/v1/jobs/{id}   — cancel a job
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


class JobState(str, Enum):
    """Canonical job states for the pipeline."""

    QUEUED = "queued"
    PROCESSING = "processing"
    DOWNLOADING = "downloading"
    NORMALIZING = "normalizing"
    TRANSCRIBING = "transcribing"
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

    @field_validator("source_type")
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        v_lower = v.lower()
        if v_lower not in ("youtube", "local"):
            raise ValueError("source_type must be 'youtube' or 'local'")
        return v_lower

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


class JobStatusResponse(BaseModel):
    """Detailed job status response."""

    video_id: str = Field(..., description="Deterministic video identifier")
    status: JobState = Field(..., description="Current job state")
    source_type: str = Field(..., description="Source type")
    source_url: str | None = Field(None, description="Source URL")
    error_message: str | None = Field(None, description="Error if failed")
    was_normalized: bool = Field(False, description="Whether media was normalized")
    duration_seconds: float | None = Field(None, description="Media duration")
    pipeline_duration_ms: float | None = Field(None, description="Total pipeline time")
    file_size_bytes: int | None = Field(None, description="Output file size")
    created_at: str | None = Field(None, description="Creation timestamp")
    updated_at: str | None = Field(None, description="Last update timestamp")
    artifact_count: int = Field(0, description="Number of registered artifacts")
    clip_count: int = Field(0, description="Number of detected clip candidates")


class JobListQuery(BaseModel):
    """Query parameters for listing jobs."""

    status: JobState | None = Field(None, description="Filter by status")
    source_type: str | None = Field(None, description="Filter by source type")
    limit: int = Field(50, ge=1, le=500, description="Max results")
    offset: int = Field(0, ge=0, description="Result offset")


class JobListResponse(BaseModel):
    """Paginated list of jobs."""

    jobs: list[JobStatusResponse] = Field(default_factory=list)
    total: int = Field(0, description="Total matching jobs")
    limit: int = Field(50, description="Page size")
    offset: int = Field(0, description="Current offset")
