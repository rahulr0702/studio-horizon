"""
utils/time_utils.py

Time-related utilities for clip_detection_engine.
All operations are stateless and deterministic.
"""

from __future__ import annotations

from typing import List, Tuple


def format_timestamp(seconds: float) -> str:
    """Format seconds to SRT-style HH:MM:SS,mmm string."""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds to WebVTT-style HH:MM:SS.mmm string."""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def format_duration_human(seconds: float) -> str:
    """Human-readable duration, e.g. '2m 34s' or '1h 05m'."""
    if seconds < 0:
        seconds = 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def overlaps(a_start: float, a_end: float, b_start: float, b_end: float, tolerance: float = 0.0) -> bool:
    """Check if two time ranges overlap, with optional tolerance."""
    return (a_start - tolerance) < b_end and (b_start - tolerance) < a_end


def gap_duration(prev_end: float, next_start: float) -> float:
    """Duration of silence/gap between two segments. Returns 0 if they overlap."""
    return max(0.0, next_start - prev_end)


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp value to [lo, hi] range."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def normalize_scores(values: List[float]) -> List[float]:
    """Min-max normalize a list of floats to [0, 1]. Returns zeros if all equal."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi - lo < 1e-9:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]
