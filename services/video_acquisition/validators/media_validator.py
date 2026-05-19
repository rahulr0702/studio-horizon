"""
validators/media_validator.py

Post-download media integrity checks.
All checks are performed via ffprobe — no file content is loaded into RAM.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..exceptions.acquisition_errors import (
    CorruptedMediaError,
    FFmpegError,
    UnsupportedFormatError,
)
from ..logging_config import get_logger

logger = get_logger("validators.media")


# Containers and codecs the pipeline can process
SUPPORTED_VIDEO_CODECS = {"h264", "hevc", "vp9", "av1", "mpeg4", "prores"}
SUPPORTED_AUDIO_CODECS = {"aac", "mp3", "opus", "vorbis", "pcm_s16le", "flac"}
SUPPORTED_CONTAINERS = {"mp4", "mkv", "webm", "mov", "avi", "m4v"}


@dataclass(frozen=True)
class MediaValidationResult:
    is_valid: bool
    has_video: bool
    has_audio: bool
    container: Optional[str]
    video_codec: Optional[str]
    audio_codec: Optional[str]
    error: Optional[str]


def check_ffmpeg_available(ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> None:
    """
    Verify that ffmpeg and ffprobe are reachable.
    Raises EnvironmentError if either is missing.
    Call once at application startup.
    """
    for binary in (ffmpeg_bin, ffprobe_bin):
        if not shutil.which(binary):
            raise EnvironmentError(
                f"Required binary not found on PATH: {binary!r}. "
                "Install FFmpeg: https://ffmpeg.org/download.html"
            )
    logger.debug("FFmpeg binaries confirmed available")


def validate_media_file(
    file_path: Path,
    ffprobe_bin: str = "ffprobe",
    require_audio: bool = False,
) -> MediaValidationResult:
    """
    Run ffprobe on the file and validate streams.

    Args:
        file_path: Path to the media file.
        ffprobe_bin: Path or name of the ffprobe binary.
        require_audio: If True, files without audio are considered invalid.

    Returns:
        MediaValidationResult — does NOT raise.
    """
    if not file_path.exists():
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=False,
            container=None, video_codec=None, audio_codec=None,
            error=f"File not found: {file_path}",
        )

    if file_path.stat().st_size == 0:
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=False,
            container=None, video_codec=None, audio_codec=None,
            error="File is empty (0 bytes)",
        )

    try:
        result = subprocess.run(
            [
                ffprobe_bin,
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-show_format",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=False,
            container=None, video_codec=None, audio_codec=None,
            error="ffprobe timed out — file may be corrupted",
        )
    except FileNotFoundError:
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=False,
            container=None, video_codec=None, audio_codec=None,
            error=f"ffprobe binary not found: {ffprobe_bin!r}",
        )

    if result.returncode != 0:

        print("\n========== FFPROBE DEBUG ==========")
        print("RETURN CODE:", result.returncode)
        print("STDOUT:")
        print(result.stdout)
        print("STDERR:")
        print(result.stderr)
        print("===================================\n")

        return MediaValidationResult(
            is_valid=False,
            has_video=False,
            has_audio=False,
            container=None,
            video_codec=None,
            audio_codec=None,
            error=f"ffprobe returned error: {result.stderr.strip()}",
        )

    import json as _json
    try:
        probe = _json.loads(result.stdout)
    except _json.JSONDecodeError as exc:
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=False,
            container=None, video_codec=None, audio_codec=None,
            error=f"Could not parse ffprobe output: {exc}",
        )

    streams = probe.get("streams", [])
    fmt = probe.get("format", {})
    container = fmt.get("format_name", "").split(",")[0].strip() if fmt else None

    video_codec = None
    audio_codec = None
    has_video = False
    has_audio = False

    for stream in streams:
        codec_type = stream.get("codec_type", "")
        codec_name = stream.get("codec_name", "")
        if codec_type == "video" and not has_video:
            has_video = True
            video_codec = codec_name
        elif codec_type == "audio" and not has_audio:
            has_audio = True
            audio_codec = codec_name

    if not has_video:
        return MediaValidationResult(
            is_valid=False, has_video=False, has_audio=has_audio,
            container=container, video_codec=None, audio_codec=audio_codec,
            error="No video stream found",
        )

    if require_audio and not has_audio:
        return MediaValidationResult(
            is_valid=False, has_video=True, has_audio=False,
            container=container, video_codec=video_codec, audio_codec=None,
            error="No audio stream found (audio required)",
        )

    # Codec compatibility check (warn but don't fail — normalisation handles it)
    if video_codec and video_codec not in SUPPORTED_VIDEO_CODECS:
        logger.warning(
            "Video codec may require normalisation",
            extra={"stage": "validation"},
        )

    return MediaValidationResult(
        is_valid=True,
        has_video=has_video,
        has_audio=has_audio,
        container=container,
        video_codec=video_codec,
        audio_codec=audio_codec,
        error=None,
    )
