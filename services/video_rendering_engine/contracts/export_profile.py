"""
Export profile contracts — platform-specific rendering profiles.

Defines reusable export configuration for TikTok, YouTube Shorts,
Instagram Reels, and custom profiles.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class PlatformTarget(str, Enum):
    """Supported export platform targets."""

    TIKTOK = "tiktok"
    YOUTUBE_SHORTS = "youtube_shorts"
    INSTAGRAM_REELS = "instagram_reels"
    CUSTOM = "custom"
    MASTER = "master"


class SubtitleStyleRef(BaseModel):
    """
    Reference to a named subtitle style/theme.

    The actual style definitions live in subtitle.styler.
    """

    style_name: str = Field(default="default")
    font_size: int = Field(default=48, ge=8, le=200)
    font_color: str = Field(default="#FFFFFF")
    outline_color: str = Field(default="#000000")
    outline_width: int = Field(default=2, ge=0, le=10)
    background_opacity: float = Field(default=0.0, ge=0.0, le=1.0)
    vertical_position_percent: float = Field(
        default=85.0, ge=0.0, le=100.0,
        description="Percentage from top of frame",
    )
    word_timing_enabled: bool = Field(default=False)
    karaoke_enabled: bool = Field(default=False)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class CodecSettings(BaseModel):
    """
    Codec and encoder configuration for an export profile.

    Designed for future GPU encoder strategies (NVENC, VAAPI, etc.).
    """

    video_codec: str = Field(default="libx264")
    audio_codec: str = Field(default="aac")
    pixel_format: str = Field(default="yuv420p")
    preset: str = Field(default="fast")
    crf: Optional[int] = Field(default=None, ge=0, le=51)
    video_bitrate: str = Field(default="8M")
    max_video_bitrate: Optional[str] = Field(default=None)
    audio_bitrate: str = Field(default="128k")
    audio_sample_rate: int = Field(default=44100, ge=8000)
    audio_channels: int = Field(default=2, ge=1)
    profile: Optional[str] = Field(default=None)
    level: Optional[str] = Field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ExportProfile(BaseModel):
    """
    Reusable export profile for a target platform.

    Controls resolution, bitrate, fps, subtitle style, codec settings,
    and container format. Profiles are versioned and registered in the
    profile registry.
    """

    name: str = Field(description="Unique profile name")
    platform: PlatformTarget = PlatformTarget.CUSTOM
    width: int = Field(default=1080, ge=1)
    height: int = Field(default=1920, ge=1)
    fps: float = Field(default=30.0, gt=0)
    container: str = Field(default="mp4")
    codec_settings: CodecSettings = Field(default_factory=CodecSettings)
    subtitle_style: SubtitleStyleRef = Field(default_factory=SubtitleStyleRef)
    description: str = Field(default="")

    @property
    def resolution(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def is_vertical(self) -> bool:
        return self.height > self.width

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height} @ {self.fps}fps"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_ffmpeg_output_args(self) -> list[str]:
        """Generate FFmpeg output arguments from this profile."""
        args = []
        args.extend(["-c:v", self.codec_settings.video_codec])
        args.extend(["-preset", self.codec_settings.preset])
        if self.codec_settings.crf is not None:
            args.extend(["-crf", str(self.codec_settings.crf)])
        args.extend(["-b:v", self.codec_settings.video_bitrate])
        if self.codec_settings.max_video_bitrate:
            args.extend(["-maxrate", self.codec_settings.max_video_bitrate])
        args.extend(["-c:a", self.codec_settings.audio_codec])
        args.extend(["-b:a", self.codec_settings.audio_bitrate])
        args.extend(["-ar", str(self.codec_settings.audio_sample_rate)])
        args.extend(["-ac", str(self.codec_settings.audio_channels)])
        args.extend(["-pix_fmt", self.codec_settings.pixel_format])
        args.extend(["-r", str(self.fps)])
        if self.codec_settings.profile:
            args.extend(["-profile:v", self.codec_settings.profile])
        if self.codec_settings.level:
            args.extend(["-level:v", self.codec_settings.level])
        return args


# Pre-defined platform profiles
TIKTOK_PROFILE = ExportProfile(
    name="tiktok",
    platform=PlatformTarget.TIKTOK,
    width=1080,
    height=1920,
    fps=30.0,
    description="TikTok vertical video (9:16, up to 10 min)",
    codec_settings=CodecSettings(
        video_bitrate="6M",
        max_video_bitrate="8M",
        audio_bitrate="128k",
    ),
)

YOUTUBE_SHORTS_PROFILE = ExportProfile(
    name="youtube_shorts",
    platform=PlatformTarget.YOUTUBE_SHORTS,
    width=1080,
    height=1920,
    fps=30.0,
    description="YouTube Shorts vertical video (9:16, up to 60s)",
    codec_settings=CodecSettings(
        video_bitrate="8M",
        max_video_bitrate="12M",
        audio_bitrate="128k",
    ),
)

INSTAGRAM_REELS_PROFILE = ExportProfile(
    name="instagram_reels",
    platform=PlatformTarget.INSTAGRAM_REELS,
    width=1080,
    height=1920,
    fps=30.0,
    description="Instagram Reels vertical video (9:16, up to 90s)",
    codec_settings=CodecSettings(
        video_bitrate="5M",
        max_video_bitrate="7M",
        audio_bitrate="128k",
    ),
)

MASTER_PROFILE = ExportProfile(
    name="master",
    platform=PlatformTarget.MASTER,
    width=1920,
    height=1080,
    fps=30.0,
    container="mp4",
    description="Master export (16:9, high quality)",
    codec_settings=CodecSettings(
        video_codec="libx264",
        video_bitrate="16M",
        max_video_bitrate="20M",
        crf=18,
        audio_bitrate="192k",
        audio_sample_rate=48000,
    ),
)
