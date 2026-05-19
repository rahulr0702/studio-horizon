"""
normalizers/profile_detector.py

Media-profile analysis stage for the normalization pipeline.

Probes a media file and determines compatibility with pipeline requirements.
Used by NormalizationPipeline to decide whether stream copy, selective
transcode, or full transcode is needed.

All checks are ffprobe-based — no video data is loaded into RAM.

Future: this profile data can be annotated with ML-based quality scores
or distributed to worker queues for scheduling decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import AcquisitionConfig
from ..exceptions.acquisition_errors import MetadataExtractionError
from ..logging_config import get_logger
from ..metadata.extractor import probe_media

logger = get_logger("normalizers.profile_detector")

# Pipeline target constants
TARGET_CONTAINER = "mp4"
TARGET_VIDEO_CODEC = "h264"
TARGET_AUDIO_CODEC = "aac"
TARGET_PIXEL_FORMAT = "yuv420p"


@dataclass(frozen=True)
class MediaProfile:
    """
    Deterministic compatibility profile for a media file.

    Every field is derived from ffprobe output. The `is_*_compliant` and
    derived `needs_*` properties encode the pipeline's normalization rules
    so that NormalizationPipeline can make optimal stream-copy decisions.
    """

    container: str
    video_codec: str
    audio_codec: Optional[str]
    pixel_format: str
    fps: float
    width: int
    height: int
    has_audio: bool
    audio_channels: int
    audio_sample_rate: int

    # Compliance against pipeline target
    is_container_compliant: bool
    is_video_codec_compliant: bool
    is_audio_codec_compliant: bool
    is_pixel_format_compliant: bool
    is_fps_compliant: bool
    is_audio_channels_compliant: bool
    is_audio_sample_rate_compliant: bool

    # Derived decisions (computed once at construction)
    needs_video_transcode: bool
    needs_audio_transcode: bool
    is_fully_compliant: bool


def detect_profile(
    video_path: Path,
    config: AcquisitionConfig,
    ffprobe_bin: str = "ffprobe",
) -> MediaProfile:
    """
    Run ffprobe on *video_path* and build a MediaProfile.

    Returns a complete profile even for non-compliant media. If probing
    fails entirely, a fallback profile is returned with all compliance
    flags set to False (safe default — forces full transcode).

    Raises:
        MetadataExtractionError: only if probe itself fails (caller
            should treat this as a non-recoverable error).
    """
    try:
        probe = probe_media(video_path, ffprobe_bin)
    except Exception as exc:
        logger.error(
            f"Profile detection failed for {video_path.name}, "
            f"falling back to full transcode: {exc}",
            extra={"stage": "profile_detect"},
        )
        return _fallback_profile()

    streams = probe.get("streams", [])
    fmt = probe.get("format", {})

    # ── Container ─────────────────────────────────────────────────────
    raw_container = (fmt.get("format_name") or "").split(",")[0].strip()
    container = raw_container.lower() if raw_container else "unknown"
    is_container_compliant = container == TARGET_CONTAINER

    # ── Video stream ──────────────────────────────────────────────────
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )

    if video_stream is None:
        logger.warning(
            f"No video stream in {video_path.name}, forcing transcode",
            extra={"stage": "profile_detect"},
        )
        return _fallback_profile()

    video_codec = (video_stream.get("codec_name") or "unknown").lower()
    pixel_format = (video_stream.get("pix_fmt") or "unknown").lower()
    fps = _parse_fps(video_stream)
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))

    is_video_codec_compliant = video_codec == TARGET_VIDEO_CODEC
    is_pixel_format_compliant = pixel_format == TARGET_PIXEL_FORMAT

    target_fps = config.NORMALIZE_TARGET_FPS
    is_fps_compliant = (target_fps <= 0) or (abs(fps - target_fps) < 0.01)

    # ── Audio stream ──────────────────────────────────────────────────
    audio_stream = next(
        (s for s in streams if s.get("codec_type") == "audio"), None
    )

    has_audio = audio_stream is not None
    audio_codec: Optional[str] = None
    audio_channels = 0
    audio_sample_rate = 0
    is_audio_codec_compliant = False
    is_audio_channels_compliant = False
    is_audio_sample_rate_compliant = False

    if audio_stream:
        audio_codec = (audio_stream.get("codec_name") or "unknown").lower()
        try:
            audio_channels = int(audio_stream.get("channels", 0))
        except (ValueError, TypeError):
            audio_channels = 0
        try:
            raw_sr = audio_stream.get("sample_rate", "0")
            audio_sample_rate = int(raw_sr) if raw_sr != "N/A" else 0
        except (ValueError, TypeError):
            audio_sample_rate = 0

        is_audio_codec_compliant = audio_codec == TARGET_AUDIO_CODEC
        is_audio_channels_compliant = (
            audio_channels == config.NORMALIZE_TARGET_AUDIO_CHANNELS
        )
        is_audio_sample_rate_compliant = (
            audio_sample_rate == config.NORMALIZE_TARGET_AUDIO_SAMPLE_RATE
        )

    # ── Derived decisions ─────────────────────────────────────────────
    needs_video_transcode = not (
        is_video_codec_compliant
        and is_pixel_format_compliant
        and is_fps_compliant
    )

    needs_audio_transcode = not (
        is_audio_codec_compliant
        and is_audio_channels_compliant
        and is_audio_sample_rate_compliant
    )

    is_fully_compliant = (
        is_container_compliant
        and is_video_codec_compliant
        and is_pixel_format_compliant
        and is_fps_compliant
        and is_audio_codec_compliant
        and is_audio_channels_compliant
        and is_audio_sample_rate_compliant
    )

    profile = MediaProfile(
        container=container,
        video_codec=video_codec,
        audio_codec=audio_codec,
        pixel_format=pixel_format,
        fps=fps,
        width=width,
        height=height,
        has_audio=has_audio,
        audio_channels=audio_channels,
        audio_sample_rate=audio_sample_rate,
        is_container_compliant=is_container_compliant,
        is_video_codec_compliant=is_video_codec_compliant,
        is_audio_codec_compliant=is_audio_codec_compliant,
        is_pixel_format_compliant=is_pixel_format_compliant,
        is_fps_compliant=is_fps_compliant,
        is_audio_channels_compliant=is_audio_channels_compliant,
        is_audio_sample_rate_compliant=is_audio_sample_rate_compliant,
        needs_video_transcode=needs_video_transcode,
        needs_audio_transcode=needs_audio_transcode,
        is_fully_compliant=is_fully_compliant,
    )

    logger.info(
        f"Profile for {video_path.name}: "
        f"container={container} "
        f"video={video_codec}/{pixel_format}/{fps:.2f}fps "
        f"audio={audio_codec or 'none'}/{audio_channels}ch/{audio_sample_rate}Hz "
        f"compliant={is_fully_compliant} "
        f"needs_video_transcode={needs_video_transcode} "
        f"needs_audio_transcode={needs_audio_transcode}",
        extra={"stage": "profile_detect"},
    )

    return profile


def _parse_fps(video_stream: dict) -> float:
    """Parse FPS from ffprobe stream dict, trying r_frame_rate first."""
    fps = 0.0
    raw = video_stream.get("r_frame_rate", "0/1")
    if raw and raw != "N/A":
        try:
            if "/" in raw:
                num, den = raw.split("/", 1)
                den_int = int(den)
                if den_int > 0:
                    fps = int(num) / den_int
            else:
                fps = float(raw)
        except (ValueError, ZeroDivisionError):
            pass
    if fps <= 0:
        raw = video_stream.get("avg_frame_rate", "30/1")
        try:
            if "/" in raw:
                num, den = raw.split("/", 1)
                den_int = int(den)
                if den_int > 0:
                    fps = int(num) / den_int
            else:
                fps = float(raw)
        except (ValueError, ZeroDivisionError):
            fps = 30.0
    return fps


def _fallback_profile() -> MediaProfile:
    """Return a fully-noncompliant profile when probing fails."""
    return MediaProfile(
        container="unknown",
        video_codec="unknown",
        audio_codec=None,
        pixel_format="unknown",
        fps=0.0,
        width=0,
        height=0,
        has_audio=False,
        audio_channels=0,
        audio_sample_rate=0,
        is_container_compliant=False,
        is_video_codec_compliant=False,
        is_audio_codec_compliant=False,
        is_pixel_format_compliant=False,
        is_fps_compliant=False,
        is_audio_channels_compliant=False,
        is_audio_sample_rate_compliant=False,
        needs_video_transcode=True,
        needs_audio_transcode=True,
        is_fully_compliant=False,
    )
