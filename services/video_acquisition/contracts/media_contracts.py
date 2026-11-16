"""
contracts/media_contracts.py

Defines the canonical output contract for the video_acquisition module.
All downstream services (transcription, scene_analysis, clip_detection, etc.)
consume a MediaObject produced here. Do NOT change field names without
versioning — downstream modules depend on this schema.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class SourceType(str, Enum):
    YOUTUBE = "youtube"
    LOCAL = "local"
    CLOUD = "cloud"          # reserved for future use


class MediaStatus(str, Enum):
    PENDING = "pending"
    DOWNLOADING = "downloading"
    NORMALIZING = "normalizing"
    READY = "ready"
    FAILED = "failed"
    PARTIAL = "partial"      # download incomplete but recoverable


class Resolution(BaseModel):
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    @property
    def label(self) -> str:
        """Human-readable label e.g. '1080p'."""
        return f"{self.height}p"

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


class AudioInfo(BaseModel):
    codec: str
    channels: int = Field(..., ge=1)
    sample_rate: int = Field(..., ge=8000)
    bitrate_kbps: Optional[int] = None


class VideoInfo(BaseModel):
    codec: str
    fps: float = Field(..., gt=0)
    resolution: Resolution
    bitrate_kbps: Optional[int] = None
    has_audio: bool = True


class MediaObject(BaseModel):
    """
    Canonical output contract for video_acquisition.

    Every downstream module receives an instance of this model.
    All paths are absolute strings to avoid cross-platform issues.
    """

    video_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_type: SourceType
    source_url: Optional[str] = None          # None for local uploads
    title: str
    duration_seconds: float = Field(..., gt=0)

    # Media properties (populated after probing)
    video: VideoInfo
    audio: Optional[AudioInfo] = None

    # File paths (absolute strings)
    local_video_path: str
    local_audio_path: Optional[str] = None    # separate audio track if extracted
    thumbnail_path: Optional[str] = None

    # Lifecycle
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: MediaStatus = MediaStatus.PENDING
    error_message: Optional[str] = None
    error_code: Optional[str] = None
    error_recoverable: bool = False

    # Provenance metadata (useful for analytics & debugging)
    original_resolution: Optional[Resolution] = None
    was_normalized: bool = False
    download_duration_seconds: Optional[float] = None

    @field_validator("local_video_path")
    @classmethod
    def path_must_be_absolute(cls, v: str) -> str:
        p = Path(v)
        if not p.is_absolute():
            raise ValueError(f"local_video_path must be absolute: {v}")
        return v

    @model_validator(mode="after")
    def ready_status_requires_paths(self) -> "MediaObject":
        if self.status == MediaStatus.READY:
            if not Path(self.local_video_path).exists():
                raise ValueError(
                    "status=ready but local_video_path does not exist on disk"
                )
        return self

    # Convenience shortcuts consumed by downstream modules
    @property
    def fps(self) -> float:
        return self.video.fps

    @property
    def resolution(self) -> Resolution:
        return self.video.resolution

    @property
    def video_codec(self) -> str:
        return self.video.codec

    @property
    def audio_codec(self) -> Optional[str]:
        return self.audio.codec if self.audio else None

    @property
    def audio_channels(self) -> Optional[int]:
        return self.audio.channels if self.audio else None

    def to_pipeline_dict(self) -> dict:
        """
        Serialise to a plain dict for inter-process or IPC handoff.
        Paths are kept as strings so JSON serialisation is safe.
        """
        return self.model_dump(mode="json")

    class Config:
        use_enum_values = True
