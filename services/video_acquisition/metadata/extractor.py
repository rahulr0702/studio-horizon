"""
metadata/extractor.py

Extracts structured metadata from media files using ffprobe.
Returns typed objects — callers never parse raw ffprobe JSON.

All operations are subprocess-based (no file content in RAM).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

from ..contracts.media_contracts import AudioInfo, Resolution, VideoInfo
from ..exceptions.acquisition_errors import MetadataExtractionError
from ..logging_config import get_logger

logger = get_logger("metadata.extractor")


def probe_media(file_path: Path, ffprobe_bin: str = "ffprobe") -> dict:
    """
    Run ffprobe and return the raw parsed JSON dict.
    Raises MetadataExtractionError on failure.
    """
    if not file_path.exists():
        raise MetadataExtractionError(f"File not found for probing: {file_path}")

    cmd = [
        ffprobe_bin,
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        str(file_path),
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=30
        )
    except subprocess.TimeoutExpired as exc:
        raise MetadataExtractionError(
            f"ffprobe timed out probing {file_path}"
        ) from exc
    except FileNotFoundError as exc:
        raise MetadataExtractionError(
            f"ffprobe binary not found: {ffprobe_bin!r}"
        ) from exc

    if result.returncode != 0:
        raise MetadataExtractionError(
            f"ffprobe failed (rc={result.returncode}): {result.stderr.strip()}"
        )

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MetadataExtractionError(
            f"Could not parse ffprobe JSON output: {exc}"
        ) from exc


def extract_video_info(probe_data: dict) -> VideoInfo:
    """Extract VideoInfo from probe_data. Raises MetadataExtractionError if no video stream."""
    streams = probe_data.get("streams", [])
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )

    if not video_stream:
        raise MetadataExtractionError("No video stream found in probe data")

    # Parse FPS from r_frame_rate (e.g. "30/1" or "30000/1001")
    fps = _parse_rational(video_stream.get("r_frame_rate", "0/1"))
    if fps <= 0:
        fps = _parse_rational(video_stream.get("avg_frame_rate", "30/1"))

    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))

    if width <= 0 or height <= 0:
        raise MetadataExtractionError("Could not determine video resolution")

    bitrate = None
    raw_bitrate = video_stream.get("bit_rate")
    if raw_bitrate and raw_bitrate != "N/A":
        try:
            bitrate = int(raw_bitrate) // 1000
        except (ValueError, TypeError):
            pass

    return VideoInfo(
        codec=video_stream.get("codec_name", "unknown"),
        fps=fps,
        resolution=Resolution(width=width, height=height),
        bitrate_kbps=bitrate,
        has_audio=_has_audio_stream(streams),
    )


def extract_audio_info(probe_data: dict) -> Optional[AudioInfo]:
    """Extract AudioInfo from probe_data. Returns None if no audio stream."""
    streams = probe_data.get("streams", [])
    audio_stream = next(
        (s for s in streams if s.get("codec_type") == "audio"), None
    )

    if not audio_stream:
        return None

    sample_rate = 44100
    raw_sr = audio_stream.get("sample_rate")
    if raw_sr and raw_sr != "N/A":
        try:
            sample_rate = int(raw_sr)
        except (ValueError, TypeError):
            pass

    channels = int(audio_stream.get("channels", 2))

    bitrate = None
    raw_bitrate = audio_stream.get("bit_rate")
    if raw_bitrate and raw_bitrate != "N/A":
        try:
            bitrate = int(raw_bitrate) // 1000
        except (ValueError, TypeError):
            pass

    return AudioInfo(
        codec=audio_stream.get("codec_name", "unknown"),
        channels=channels,
        sample_rate=sample_rate,
        bitrate_kbps=bitrate,
    )


def extract_duration(probe_data: dict) -> float:
    """
    Extract video duration in seconds from probe_data.
    Tries format-level first, then falls back to video stream.
    """
    fmt = probe_data.get("format", {})
    raw = fmt.get("duration")
    if raw and raw != "N/A":
        try:
            return float(raw)
        except (ValueError, TypeError):
            pass

    # Fallback: read from video stream
    streams = probe_data.get("streams", [])
    for stream in streams:
        raw = stream.get("duration")
        if raw and raw != "N/A":
            try:
                return float(raw)
            except (ValueError, TypeError):
                continue

    raise MetadataExtractionError("Could not determine media duration")


def extract_title_from_probe(probe_data: dict) -> Optional[str]:
    """Extract title tag from format metadata, if present."""
    tags = probe_data.get("format", {}).get("tags", {})
    return tags.get("title") or tags.get("TITLE")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _parse_rational(rational_str: str) -> float:
    """Parse a rational number string like '30/1' or '30000/1001' into a float."""
    try:
        if "/" in rational_str:
            num, den = rational_str.split("/", 1)
            den_int = int(den)
            if den_int == 0:
                return 0.0
            return int(num) / den_int
        return float(rational_str)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _has_audio_stream(streams: list) -> bool:
    return any(s.get("codec_type") == "audio" for s in streams)
