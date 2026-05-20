"""
Render job contracts — job state, status, request/result types.

Defines the lifecycle and data contracts for individual render operations
within the broader pipeline orchestration layer.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
    RenderSettings,
)


class RenderJobState(str, Enum):
    """Lifecycle states for a single render job."""

    PENDING = "pending"
    QUEUED = "queued"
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
            RenderJobState.QUEUED,
            RenderJobState.PREPARING,
            RenderJobState.RENDERING,
        )


class RenderJobStatus(BaseModel):
    """
    Current status of a render job with diagnostics.

    Carries timing, error, and output metadata for observability.
    """

    job_id: str = Field(description="Unique render job identifier")
    video_id: str
    state: RenderJobState = RenderJobState.PENDING
    clip_count: int = 0
    clips_rendered: int = 0
    clips_failed: int = 0
    error_message: Optional[str] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    output_size_bytes: Optional[int] = None
    output_paths: list[str] = Field(default_factory=list)

    @property
    def duration_seconds(self) -> float | None:
        if self.duration_ms is not None:
            return self.duration_ms / 1000.0
        return None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RenderJobRequest(BaseModel):
    """
    Request to render one or more clips.

    Submitted by the orchestration layer or API.
    """

    video_id: str
    clip_ids: list[str] = Field(default_factory=list)
    editable_clips: list[EditableClip] = Field(default_factory=list)
    export_profile_name: str = Field(default="default")
    render_settings: Optional[RenderSettings] = None
    force_rerender: bool = False

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RenderJobResult(BaseModel):
    """
    Result of a completed render job.

    Mirrors the return contract expected by Celery tasks.
    """

    success: bool
    video_id: str
    job_id: str
    rendered_count: int = 0
    failed_count: int = 0
    duration_ms: float = 0.0
    output_files: list[str] = Field(default_factory=list)
    output_size_bytes: int = 0
    error: Optional[str] = None
    state: RenderJobState = RenderJobState.COMPLETED

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
