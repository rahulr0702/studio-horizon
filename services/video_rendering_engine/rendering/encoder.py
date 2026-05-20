"""
Encoder abstraction — hardware-agnostic encoder selection and configuration.

Provides a clean abstraction over software and hardware encoders.
Currently supports software encoding (libx264/libx265) with preparation
for NVENC, CUDA, VAAPI, and other hardware encoders.

Future:
  - GPU encoder probe and capability detection
  - Automatic encoder fallback (HW → SW on failure)
  - Encoder-specific pixel format negotiation
  - Multi-GPU selection
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class EncoderCapability(str, Enum):
    """Types of encoder capability."""

    SOFTWARE = "software"
    NVENC = "nvenc"
    CUDA = "cuda"
    VAAPI = "vaapi"
    QSV = "qsv"  # Intel QuickSync
    VIDEOTOOLBOX = "videotoolbox"  # macOS


@dataclass
class RateControl:
    """
    Rate control configuration.

    Future: scene-aware rate control, 2-pass VBR.
    """

    mode: str = "crf"  # crf, cbr, vbr
    bitrate: Optional[str] = None
    max_bitrate: Optional[str] = None
    crf: Optional[int] = None

    def to_ffmpeg_args(self) -> list[str]:
        args: list[str] = []
        if self.mode == "crf" and self.crf is not None:
            args.extend(["-crf", str(self.crf)])
        if self.bitrate:
            args.extend(["-b:v", self.bitrate])
        if self.max_bitrate:
            args.extend(["-maxrate", self.max_bitrate])
        if self.mode == "cbr" and self.bitrate:
            args.extend(["-minrate", self.bitrate])
            args.extend(["-bufsize", self.bitrate])
        return args


@dataclass
class HardwareContext:
    """
    Hardware acceleration context.

    Future: device selection, hwupload/hwdownload filter management.
    """

    enabled: bool = False
    device: Optional[str] = None
    hwaccel: Optional[str] = None
    hwaccel_output_format: Optional[str] = None

    def to_ffmpeg_args(self) -> list[str]:
        if not self.enabled:
            return []
        args: list[str] = []
        if self.hwaccel:
            args.extend(["-hwaccel", self.hwaccel])
        if self.device:
            args.extend(["-hwaccel_device", self.device])
        if self.hwaccel_output_format:
            args.extend(["-hwaccel_output_format", self.hwaccel_output_format])
        return args


@dataclass
class EncoderSelection:
    """
    Complete encoder selection encompassing codec, control, and hardware.

    This is the primary configuration object for encoding operations.
    """

    capability: EncoderCapability = EncoderCapability.SOFTWARE
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    preset: str = "fast"
    pixel_format: str = "yuv420p"
    profile: Optional[str] = None
    level: Optional[str] = None
    rate_control: RateControl = field(default_factory=RateControl)
    hardware: HardwareContext = field(default_factory=HardwareContext)

    def to_ffmpeg_args(self) -> list[str]:
        args: list[str] = []
        # Hardware setup (input-side)
        args.extend(self.hardware.to_ffmpeg_args())

        # Video encoder
        args.extend(["-c:v", self.video_codec])
        args.extend(["-preset", self.preset])
        if self.profile:
            args.extend(["-profile:v", self.profile])
        if self.level:
            args.extend(["-level:v", self.level])

        # Rate control
        args.extend(self.rate_control.to_ffmpeg_args())

        # Pixel format
        args.extend(["-pix_fmt", self.pixel_format])

        # Audio codec (fixed for now, future: per-stream selection)
        args.extend(["-c:a", self.audio_codec])

        return args

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability": self.capability.value,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "preset": self.preset,
            "pixel_format": self.pixel_format,
            "rate_control": {
                "mode": self.rate_control.mode,
                "bitrate": self.rate_control.bitrate,
                "crf": self.rate_control.crf,
            },
            "hardware": {
                "enabled": self.hardware.enabled,
                "device": self.hardware.device,
                "hwaccel": self.hardware.hwaccel,
            },
        }


class EncoderAbstraction:
    """
    High-level encoder selection and configuration.

    Provides factory methods for common encoder configurations
    and will perform capability probing in future versions.
    """

    def __init__(self) -> None:
        self._cached_capabilities: dict[str, bool] = {}

    def create_encoder(
        self,
        capability: EncoderCapability = EncoderCapability.SOFTWARE,
        h264: bool = True,
        bitrate: Optional[str] = None,
        crf: Optional[int] = None,
        preset: str = "fast",
    ) -> EncoderSelection:
        """Create encoder selection for given capability."""
        if capability == EncoderCapability.SOFTWARE:
            codec = "libx264" if h264 else "libx265"
        elif capability == EncoderCapability.NVENC:
            codec = "h264_nvenc" if h264 else "hevc_nvenc"
        elif capability == EncoderCapability.VAAPI:
            codec = "h264_vaapi" if h264 else "hevc_vaapi"
        elif capability == EncoderCapability.QSV:
            codec = "h264_qsv" if h264 else "hevc_qsv"
        elif capability == EncoderCapability.VIDEOTOOLBOX:
            codec = "h264_videotoolbox" if h264 else "hevc_videotoolbox"
        else:
            codec = "libx264"

        return EncoderSelection(
            capability=capability,
            video_codec=codec,
            preset=preset,
            rate_control=RateControl(
                mode="crf" if crf is not None else "vbr",
                crf=crf,
                bitrate=bitrate,
            ),
        )

    def from_profile(self, profile: "ExportProfile") -> EncoderSelection:
        """Build encoder selection from an ExportProfile."""
        from services.video_rendering_engine.contracts.export_profile import (
            ExportProfile,
        )

        cs = profile.codec_settings
        rc = RateControl(
            mode="crf" if cs.crf is not None else "vbr",
            crf=cs.crf,
            bitrate=cs.video_bitrate,
            max_bitrate=cs.max_video_bitrate,
        )
        return EncoderSelection(
            video_codec=cs.video_codec,
            audio_codec=cs.audio_codec,
            preset=cs.preset,
            pixel_format=cs.pixel_format,
            profile=cs.profile,
            level=cs.level,
            rate_control=rc,
        )

    def probe_capabilities(self) -> dict[str, bool]:
        """
        Probe system for available encoder capabilities.

        Future: run `ffmpeg -encoders` and parse output.
        For now, returns reasonable defaults.
        """
        if self._cached_capabilities:
            return self._cached_capabilities

        import subprocess

        capabilities: dict[str, bool] = {
            "software": True,
            "nvenc": False,
            "cuda": False,
            "vaapi": False,
            "qsv": False,
            "videotoolbox": False,
        }

        try:
            result = subprocess.run(
                ["ffmpeg", "-encoders"],
                capture_output=True, text=True, timeout=5,
            )
            encoders = result.stdout + result.stderr
            if "h264_nvenc" in encoders:
                capabilities["nvenc"] = True
            if "h264_vaapi" in encoders:
                capabilities["vaapi"] = True
            if "h264_qsv" in encoders:
                capabilities["qsv"] = True
            if "h264_videotoolbox" in encoders:
                capabilities["videotoolbox"] = True
        except Exception:
            pass

        self._cached_capabilities = capabilities
        return capabilities

    def to_dict(self) -> dict[str, Any]:
        return {
            "capabilities": self.probe_capabilities(),
        }


default_encoder = EncoderAbstraction()
