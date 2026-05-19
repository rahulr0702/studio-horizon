"""
normalizers/media_normalizer.py

Public facade for media normalisation.

This file provides the backward-compatible public API consumed by entrypoint.py.
All internal complexity (profile detection, stream-copy decisions, FFmpeg
command construction, timing instrumentation) is delegated to:

  - profile_detector.py       — media-profile analysis
  - ffmpeg_command_builder.py — FFmpeg command construction
  - normalization_pipeline.py — orchestration

Usage (unchanged):
    from .normalizers.media_normalizer import normalise_media, extract_audio_track
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import AcquisitionConfig, default_config
from ..exceptions.acquisition_errors import FFmpegError, NormalizationError
from ..logging_config import get_logger
from .normalization_pipeline import NormalizationPipeline

logger = get_logger("normalizers.media")


@dataclass
class NormalisationResult:
    was_required: bool
    output_path: Path
    error: Optional[str] = None


def needs_normalisation(
    video_path: Path,
    config: AcquisitionConfig = default_config,
    ffprobe_bin: str = "ffprobe",
) -> bool:
    """
    Returns True if the file does not already meet pipeline requirements.

    Delegates to profile_detector for comprehensive analysis.
    Fast check — does not re-encode.
    """
    from .profile_detector import detect_profile

    try:
        profile = detect_profile(video_path, config, ffprobe_bin)
        return not profile.is_fully_compliant
    except Exception:
        return True  # If we can't probe, assume normalisation is needed


def normalise_media(
    input_path: Path,
    output_path: Path,
    config: AcquisitionConfig = default_config,
    force: bool = False,
) -> NormalisationResult:
    """
    Normalise media to the standard pipeline format.

    Delegates to NormalizationPipeline for intelligent decision-making
    (stream copy vs selective transcode vs full transcode).

    Args:
        input_path: Source media file.
        output_path: Destination for the normalised file.
        config: AcquisitionConfig instance.
        force: If True, always re-encode even if not needed.

    Returns:
        NormalisationResult with output_path set.

    Raises:
        NormalizationError: If FFmpeg fails.
    """
    pipeline = NormalizationPipeline(config)
    result = pipeline.run(input_path, output_path, force=force)

    return NormalisationResult(
        was_required=result.was_required,
        output_path=result.output_path,
        error=result.error,
    )


def extract_audio_track(
    video_path: Path,
    output_path: Path,
    config: AcquisitionConfig = default_config,
) -> Path:
    """
    Extract the audio track from a video as a standalone file.
    Used by transcription_engine and voice_synthesis_engine.

    Returns the path to the extracted audio file.
    Raises FFmpegError on failure.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        config.FFMPEG_BINARY,
        "-y",
        "-i", str(video_path),
        "-vn",                          # no video
        "-c:a", "pcm_s16le",            # WAV — most compatible for Whisper
        "-ac", "1",                     # mono (Whisper prefers mono)
        "-ar", "16000",                 # 16kHz (Whisper's native sample rate)
        "-loglevel", config.FFMPEG_LOG_LEVEL,
        str(output_path),
    ]

    logger.info(
        f"Extracting audio track: {output_path.name}",
        extra={"stage": "audio_extract"},
    )

    t0 = time.monotonic()

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config.AUDIO_EXTRACT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        _safe_unlink(output_path)
        raise FFmpegError("Audio extraction timed out") from exc

    elapsed_ms = (time.monotonic() - t0) * 1000

    if result.returncode != 0:
        _safe_unlink(output_path)
        raise FFmpegError(
            f"Audio extraction failed for {video_path.name}",
            returncode=result.returncode,
            stderr=result.stderr,
        )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise FFmpegError("Audio extraction produced an empty file")

    logger.info(
        f"Audio track extracted: {output_path.name} "
        f"({elapsed_ms:.0f}ms)",
        extra={
            "stage": "audio_extract",
            "duration_ms": round(elapsed_ms, 1),
        },
    )
    return output_path


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass
