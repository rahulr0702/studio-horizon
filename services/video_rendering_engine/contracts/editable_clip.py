"""
Editable clip contracts.

Extends AI-generated ClipCandidate with human-editable overrides,
render settings, and metadata tracking for interactive editing workflows.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator


class CropOverride(BaseModel):
    """
    Crop region override for a single clip.

    Expressed as source-relative pixel coordinates.

    Future: face-tracking regions, dynamic crop windows.
    """

    x: int = Field(ge=0, description="Left edge of crop region")
    y: int = Field(ge=0, description="Top edge of crop region")
    width: int = Field(ge=1, description="Crop width in pixels")
    height: int = Field(ge=1, description="Crop height in pixels")

    @model_validator(mode="after")
    def _non_zero(self):
        if self.width < 1 or self.height < 1:
            raise ValueError("Crop dimensions must be >= 1")
        return self

    def to_ffmpeg_crop(self) -> str:
        """Return FFmpeg crop filter string: crop=w:h:x:y"""
        return f"crop={self.width}:{self.height}:{self.x}:{self.y}"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SubtitleEvent(BaseModel):
    """One explicit, clip-relative subtitle event."""

    start: float = Field(ge=0.0, description="Event start in seconds from clip start")
    end: float = Field(ge=0.0, description="Event end in seconds from clip start")
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _end_after_start(self):
        if self.end <= self.start:
            raise ValueError("subtitle event end must be > start")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SubtitleOverride(BaseModel):
    """
    Per-clip subtitle override.

    Can replace the auto-generated transcript excerpt with
    custom text, adjust timing, or apply a different style.

    ``events`` carries explicit clip-relative timing derived from real word
    timestamps. When it is empty, the renderer must use the existing estimated
    text-chunk timing and expose that fallback in its result.
    """

    text: Optional[str] = Field(
        default=None,
        description="Override subtitle text (None = use AI transcript)",
    )
    style_name: Optional[str] = Field(
        default=None,
        description="Named subtitle style/theme to apply",
    )
    vertical_offset: int = Field(
        default=0,
        description="Vertical position offset in pixels (negative = higher)",
    )
    font_size_override: Optional[int] = Field(
        default=None, ge=8, le=200,
        description="Override font size in points",
    )
    events: list[SubtitleEvent] = Field(
        default_factory=list,
        description=(
            "Explicit clip-relative caption events. Empty means the renderer "
            "will estimate timing from text."
        ),
    )
    caption_document: Optional[dict[str, Any]] = Field(
        default=None,
        description="Editable caption document (services/caption_engine); when set it is rendered as-is",
    )
    caption_style: Optional[dict[str, Any]] = Field(
        default=None, description="Effective caption style for caption_document",
    )
    caption_timing_source: str = Field(
        default="text_estimate",
        description="word_timestamps, text_estimate, or none",
    )
    caption_warnings: list[str] = Field(
        default_factory=list,
        description="Caption provenance/fallback warnings",
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExportOverride(BaseModel):
    """
    Per-clip export format overrides.

    Allows individual clips to deviate from the job-level export profile.
    """

    profile_name: Optional[str] = Field(
        default=None,
        description="Override export profile name",
    )
    resolution_override: Optional[str] = Field(
        default=None,
        description="Override resolution like '1080x1920'",
    )
    bitrate_override: Optional[str] = Field(
        default=None,
        description="Override video bitrate (e.g. '8M')",
    )
    fps_override: Optional[float] = Field(
        default=None, gt=0,
        description="Override output framerate",
    )
    codec_override: Optional[str] = Field(
        default=None,
        description="Override video codec (e.g. 'h264_nvenc')",
    )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RenderSettings(BaseModel):
    """
    Complete rendering settings for a single clip.

    Aggregates crop, subtitle, export, and encoder configuration
    into a single parameter object for the render pipeline.
    """

    width: int = Field(default=1080, ge=1)
    height: int = Field(default=1920, ge=1)
    fps: float = Field(default=30.0, gt=0)
    video_bitrate: str = Field(default="8M")
    audio_bitrate: str = Field(default="128k")
    audio_sample_rate: int = Field(default=44100, ge=8000)
    audio_channels: int = Field(default=2, ge=1)
    pixel_format: str = Field(default="yuv420p")
    preset: str = Field(default="fast")
    crf: Optional[int] = Field(default=None, ge=0, le=51)
    subtitle_enabled: bool = Field(default=True)
    subtitle_style: str = Field(default="default")
    encoder: str = Field(default="libx264")
    # "auto" measures whether a crop would lose the content (crop/layout.py).
    layout: Literal["auto", "fill", "fit_blur"] = Field(default="auto")
    # Face-aware framing decision for an automatic layout (crop/face_framing.py), recorded for the editor preview.
    framing: Optional[dict[str, Any]] = Field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ClipEditMetadata(BaseModel):
    """
    Metadata tracking for editable clip lifecycle.

    Records creation source, modification history, and
    rendering status for audit and recovery.
    """

    created_from_detection: bool = Field(
        default=True,
        description="True if generated by AI clip detection",
    )
    manually_edited: bool = Field(
        default=False,
        description="True if edited by human creator",
    )
    edit_count: int = Field(default=0, ge=0)
    last_edited_at: Optional[datetime] = Field(default=None)
    last_rendered_at: Optional[datetime] = Field(default=None)
    render_count: int = Field(default=0, ge=0)
    version: int = Field(default=1, ge=1)
    tags: list[str] = Field(default_factory=list)

    def mark_edited(self) -> None:
        self.manually_edited = True
        self.edit_count += 1
        self.last_edited_at = datetime.now(timezone.utc)
        self.version += 1

    def mark_rendered(self) -> None:
        self.render_count += 1
        self.last_rendered_at = datetime.now(timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class EditableClip(BaseModel):
    """
    An AI-generated or manually-created clip with full override support.

    This is the core editable unit in the creator workflow.
    It wraps a detected clip candidiate and adds human-editable
    overrides for start/end times, subtitles, crop, and export.

    Future: collaborative editing locks, comment threads, version history.
    """

    clip_id: str = Field(description="Deterministic clip identifier")
    video_id: str = Field(description="Source video identifier")
    source_clip_id: Optional[str] = Field(
        default=None,
        description="Original ClipCandidate.clip_id if AI-detected",
    )

    # Core timing — editable
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)

    # Content overrides
    transcript_excerpt: str = Field(default="")
    subtitle_overrides: Optional[SubtitleOverride] = Field(default=None)
    crop_overrides: Optional[CropOverride] = Field(default=None)
    export_overrides: Optional[ExportOverride] = Field(default=None)

    # Render configuration
    render_settings: RenderSettings = Field(default_factory=RenderSettings)

    # AI detection metadata (immutable reference)
    original_start_time: Optional[float] = Field(default=None)
    original_end_time: Optional[float] = Field(default=None)
    original_engagement_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # Lifecycle
    edit_metadata: ClipEditMetadata = Field(default_factory=ClipEditMetadata)
    reasons: list[str] = Field(default_factory=list)
    rank: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _end_after_start(self):
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be > start_time")
        return self

    @property
    def duration(self) -> float:
        """Clip duration in seconds."""
        return self.end_time - self.start_time

    @property
    def has_edits(self) -> bool:
        """True if any overrides are active or timing differs from original."""
        if self.start_time != (self.original_start_time or self.start_time):
            return True
        if self.end_time != (self.original_end_time or self.end_time):
            return True
        if self.subtitle_overrides is not None:
            return True
        if self.crop_overrides is not None:
            return True
        if self.export_overrides is not None:
            return True
        return False

    @property
    def is_ai_generated(self) -> bool:
        """True if this clip originated from AI clip detection."""
        return self.edit_metadata.created_from_detection

    def apply_crop(self, crop: CropOverride) -> None:
        self.crop_overrides = crop
        self.edit_metadata.mark_edited()

    def apply_subtitle(self, subtitle: SubtitleOverride) -> None:
        self.subtitle_overrides = subtitle
        self.edit_metadata.mark_edited()

    def adjust_timing(self, start: float, end: float) -> None:
        self.start_time = start
        self.end_time = end
        self.edit_metadata.mark_edited()

    def mark_rendered(self) -> None:
        self.edit_metadata.mark_rendered()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_clip_candidate(
        cls,
        clip_id: str,
        video_id: str,
        start_time: float,
        end_time: float,
        transcript_excerpt: str = "",
        engagement_score: float = 0.0,
        reasons: list[str] | None = None,
        rank: int = 0,
        source_clip_id: str | None = None,
    ) -> EditableClip:
        """
        Factory: create an EditableClip from AI detection parameters.

        Sets original timestamps so future edits are detectable.
        """
        return cls(
            clip_id=clip_id,
            video_id=video_id,
            source_clip_id=source_clip_id or clip_id,
            start_time=start_time,
            end_time=end_time,
            transcript_excerpt=transcript_excerpt,
            original_start_time=start_time,
            original_end_time=end_time,
            original_engagement_score=engagement_score,
            reasons=reasons or [],
            rank=rank,
        )
