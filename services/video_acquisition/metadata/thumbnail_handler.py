"""
metadata/thumbnail_handler.py

Extracts a single thumbnail frame from a video using FFmpeg.
Writes to disk — does NOT load image data into RAM.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..exceptions.acquisition_errors import FFmpegError
from ..logging_config import get_logger

logger = get_logger("metadata.thumbnail")


def extract_thumbnail(
    video_path: Path,
    output_path: Path,
    timestamp_offset: float = 5.0,
    width: int = 1280,
    ffmpeg_bin: str = "ffmpeg",
    ffmpeg_log_level: str = "error",
) -> Path:
    """
    Extract a single thumbnail frame from the video.

    Args:
        video_path: Source video file.
        output_path: Where to save the JPEG thumbnail.
        timestamp_offset: Seconds into the video to grab the frame.
        width: Output width in pixels (height is auto-calculated).
        ffmpeg_bin: Path or name of the ffmpeg binary.
        ffmpeg_log_level: FFmpeg -loglevel value.

    Returns:
        Path to the written thumbnail file.

    Raises:
        FFmpegError: If thumbnail extraction fails.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-y",                           # overwrite without prompt
        "-ss", str(timestamp_offset),   # seek BEFORE input for speed
        "-i", str(video_path),
        "-vframes", "1",
        "-vf", f"scale={width}:-2",     # maintain aspect ratio
        "-q:v", "2",                    # high quality JPEG
        "-loglevel", ffmpeg_log_level,
        str(output_path),
    ]

    logger.debug(
        f"Extracting thumbnail at {timestamp_offset}s",
        extra={"stage": "thumbnail"},
    )

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(
            "Thumbnail extraction timed out", returncode=-1
        ) from exc

    if result.returncode != 0:
        raise FFmpegError(
            f"Thumbnail extraction failed",
            returncode=result.returncode,
            stderr=result.stderr,
        )

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise FFmpegError("Thumbnail file was not created or is empty")

    logger.debug(f"Thumbnail saved: {output_path}", extra={"stage": "thumbnail"})
    return output_path
