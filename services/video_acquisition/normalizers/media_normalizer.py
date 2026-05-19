"""
normalizers/media_normalizer.py

Normalises downloaded media into the standard pipeline format:
  - Container: MP4
  - Video codec: H.264 (libx264)
  - Audio codec: AAC
  - Audio channels: stereo (2)
  - Audio sample rate: 44100 Hz

Normalisation is skipped if the file already meets all requirements,
avoiding an unnecessary re-encode and preserving quality.

FFmpeg is invoked as a subprocess. No video data is loaded into RAM.
"""

from __future__ import annotations

import subprocess
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import AcquisitionConfig, default_config
from ..exceptions.acquisition_errors import FFmpegError, NormalizationError
from ..logging_config import get_logger
from ..metadata.extractor import probe_media, extract_video_info, extract_audio_info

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
    Fast check — does not re-encode.
    """
    try:
        probe = probe_media(video_path, ffprobe_bin)
        video = extract_video_info(probe)
        audio = extract_audio_info(probe)
    except Exception:
        return True  # If we can't probe, assume normalisation is needed

    video_ok = video.codec.lower() in ("h264", "avc")
    audio_ok = (
        audio is not None
        and audio.codec.lower() in ("aac",)
        and audio.channels == config.NORMALIZE_TARGET_AUDIO_CHANNELS
        and audio.sample_rate == config.NORMALIZE_TARGET_AUDIO_SAMPLE_RATE
    )
    container_ok = video_path.suffix.lower() == ".mp4"

    return not (video_ok and audio_ok and container_ok)


def normalise_media(
    input_path: Path,
    output_path: Path,
    config: AcquisitionConfig = default_config,
    force: bool = False,
) -> NormalisationResult:
    """
    Normalise media to the standard pipeline format.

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
    if not force and not needs_normalisation(input_path, config, config.FFPROBE_BINARY):
        logger.info(
            f"Normalisation not required, using original: {input_path.name}",
            extra={"stage": "normalise"},
        )
        # Symlink or copy — use copy for safety across filesystems
        if input_path.resolve() != output_path.resolve():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(input_path), str(output_path))
        return NormalisationResult(was_required=False, output_path=output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output = output_path.parent / f"{output_path.stem}_temp.mp4"

    # Build FFmpeg command
    cmd = [
        config.FFMPEG_BINARY,
        "-y",
        "-i", str(input_path),
        # Video
        "-c:v", config.NORMALIZE_VIDEO_CODEC,
        "-preset", "fast",
        "-crf", "18",               # visually lossless
        "-movflags", "+faststart",  # web-optimised MP4 (moov atom at front)
        "-pix_fmt", "yuv420p",      # maximum compatibility
    ]

    # FPS normalisation (if configured)
    if config.NORMALIZE_TARGET_FPS > 0:
        cmd += ["-r", str(config.NORMALIZE_TARGET_FPS)]

    cmd += [
        # Audio
        "-c:a", config.NORMALIZE_AUDIO_CODEC,
        "-ac", str(config.NORMALIZE_TARGET_AUDIO_CHANNELS),
        "-ar", str(config.NORMALIZE_TARGET_AUDIO_SAMPLE_RATE),
        # Logging
        "-loglevel", config.FFMPEG_LOG_LEVEL,
        str(temp_output),
    ]

    logger.info(
        f"Normalising: {input_path.name} → {output_path.name}",
        extra={"stage": "normalise"},
    )

    try:
        print("\nFFMPEG COMMAND:")
        print(cmd)

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800
        )

        print("\nFFMPEG STDERR:")
        print(result.stderr)
    except subprocess.TimeoutExpired as exc:
        _safe_unlink(temp_output)
        raise NormalizationError(
            f"FFmpeg normalisation timed out after 30 minutes: {input_path}"
        ) from exc

    if result.returncode != 0:
        _safe_unlink(temp_output)
        raise FFmpegError(
            f"FFmpeg normalisation failed for {input_path.name}",
            returncode=result.returncode,
            stderr=result.stderr,
        )

    if not temp_output.exists() or temp_output.stat().st_size == 0:
        raise NormalizationError(
            f"FFmpeg produced an empty output file for {input_path.name}"
        )

    # Atomic rename from temp → final
    # Windows can briefly lock files after FFmpeg exits
    if output_path.exists():
        output_path.unlink()

    shutil.move(str(temp_output), str(output_path))

    logger.info(
        f"Normalisation complete: {output_path.name}",
        extra={"stage": "normalise"},
    )

    return NormalisationResult(was_required=True, output_path=output_path)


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

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired as exc:
        _safe_unlink(output_path)
        raise FFmpegError("Audio extraction timed out") from exc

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
        f"Audio track extracted: {output_path.name}",
        extra={"stage": "audio_extract"},
    )
    return output_path


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass
