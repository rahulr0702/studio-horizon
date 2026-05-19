"""
utils/timestamp_utils.py

Timestamp manipulation utilities for transcription_engine.

All timestamp arithmetic is isolated here to ensure deterministic,
consistent behaviour across subtitle_engine, clip_detection_engine,
and any other consumer of transcript data.

RULE: timestamps are always float seconds from media start.
      SRT/VTT timecode string conversion happens here, not in contracts.
"""
from __future__ import annotations

import math


def seconds_to_srt_timecode(seconds: float) -> str:
    """
    Convert float seconds to SRT timecode: HH:MM:SS,mmm
    
    >>> seconds_to_srt_timecode(0.0)
    '00:00:00,000'
    >>> seconds_to_srt_timecode(125.456)
    '00:02:05,456'
    >>> seconds_to_srt_timecode(3661.999)
    '01:01:01,999'
    """
    if seconds < 0:
        seconds = 0.0
    
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def seconds_to_vtt_timecode(seconds: float) -> str:
    """
    Convert float seconds to WebVTT timecode: HH:MM:SS.mmm
    Note: VTT uses '.' not ',' as the millisecond separator.

    >>> seconds_to_vtt_timecode(125.456)
    '00:02:05.456'
    """
    if seconds < 0:
        seconds = 0.0
    
    total_ms = int(round(seconds * 1000))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def srt_timecode_to_seconds(timecode: str) -> float:
    """
    Parse SRT timecode (HH:MM:SS,mmm) back to float seconds.
    Raises ValueError on malformed input.
    """
    try:
        time_part, ms_part = timecode.split(",")
        h, m, s = time_part.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms_part) / 1000.0
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid SRT timecode: {timecode!r}") from exc


def clamp_timestamp(ts: float, min_ts: float = 0.0, max_ts: float | None = None) -> float:
    """
    Clamp a timestamp to [min_ts, max_ts].
    Prevents out-of-bounds timestamps from reaching subtitle_engine.
    """
    ts = max(ts, min_ts)
    if max_ts is not None:
        ts = min(ts, max_ts)
    return ts


def align_segment_timestamps(
    start: float,
    end: float,
    media_duration: float,
    min_duration: float = 0.05,
) -> tuple[float, float]:
    """
    Ensure start/end are valid within the media and have a minimum duration.
    
    This is called before writing TranscriptSegment objects to prevent
    zero-duration or out-of-bounds segments from reaching downstream modules.
    
    Returns (clamped_start, clamped_end).
    """
    start = clamp_timestamp(start, 0.0, media_duration)
    end = clamp_timestamp(end, 0.0, media_duration)
    
    if end <= start:
        end = min(start + min_duration, media_duration)
    
    return start, end


def compute_progress(current_ts: float, total_duration: float) -> float:
    """
    Compute transcription progress as [0.0, 1.0] based on current timestamp.
    Clipped to [0, 1] — never exceeds bounds.
    """
    if total_duration <= 0:
        return 0.0
    return max(0.0, min(1.0, current_ts / total_duration))


def chunk_timestamps(
    total_duration: float,
    chunk_size_seconds: float = 30.0,
) -> list[tuple[float, float]]:
    """
    Divide a media duration into (start, end) chunks.
    
    Reserved for future chunked transcription support (very long files).
    Not currently used in the main pipeline — faster-whisper handles
    chunking internally.
    
    >>> chunk_timestamps(95.0, 30.0)
    [(0.0, 30.0), (30.0, 60.0), (60.0, 90.0), (90.0, 95.0)]
    """
    chunks = []
    start = 0.0
    while start < total_duration:
        end = min(start + chunk_size_seconds, total_duration)
        chunks.append((start, end))
        start = end
    return chunks
