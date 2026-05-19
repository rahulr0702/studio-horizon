"""
validators/url_validator.py

Validates and classifies incoming source URLs before any network call.

Design decisions:
- Pure functions, no I/O. Fast and testable.
- Returns structured results rather than raising directly — callers decide
  whether to raise or log.
- Regex patterns are compiled once at module load.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from urllib.parse import urlparse, parse_qs


class Platform(str, Enum):
    YOUTUBE = "youtube"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class URLValidationResult:
    is_valid: bool
    platform: Platform
    video_id: Optional[str]
    normalised_url: Optional[str]
    error: Optional[str]


# ── Compiled patterns ──────────────────────────────────────────────────────────

_YOUTUBE_PATTERNS = [
    # Standard watch URL
    re.compile(r"(?:https?://)?(?:www\.)?youtube\.com/watch\?.*v=([a-zA-Z0-9_-]{11})"),
    # Short URL
    re.compile(r"(?:https?://)?youtu\.be/([a-zA-Z0-9_-]{11})"),
    # Embed URL
    re.compile(r"(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})"),
    # Shorts
    re.compile(r"(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]{11})"),
]

_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")


def validate_youtube_url(url: str) -> URLValidationResult:
    """
    Validates a YouTube URL and extracts the video ID.

    Returns a URLValidationResult — does NOT raise exceptions.
    """
    url = url.strip()

    if not url:
        return URLValidationResult(
            is_valid=False,
            platform=Platform.YOUTUBE,
            video_id=None,
            normalised_url=None,
            error="Empty URL provided",
        )

    for pattern in _YOUTUBE_PATTERNS:
        match = pattern.search(url)
        if match:
            video_id = match.group(1)
            normalised = f"https://www.youtube.com/watch?v={video_id}"
            return URLValidationResult(
                is_valid=True,
                platform=Platform.YOUTUBE,
                video_id=video_id,
                normalised_url=normalised,
                error=None,
            )

    # Attempt query-string parse as fallback
    try:
        parsed = urlparse(url)
        if "youtube.com" in parsed.netloc:
            qs = parse_qs(parsed.query)
            if "v" in qs:
                video_id = qs["v"][0]
                if _YOUTUBE_VIDEO_ID_RE.match(video_id):
                    normalised = f"https://www.youtube.com/watch?v={video_id}"
                    return URLValidationResult(
                        is_valid=True,
                        platform=Platform.YOUTUBE,
                        video_id=video_id,
                        normalised_url=normalised,
                        error=None,
                    )
    except Exception:
        pass

    return URLValidationResult(
        is_valid=False,
        platform=Platform.UNKNOWN,
        video_id=None,
        normalised_url=None,
        error=f"URL does not match any supported YouTube format: {url!r}",
    )


def classify_url(url: str) -> URLValidationResult:
    """
    Entry point for URL classification.
    Currently supports YouTube; extensible to other platforms.
    """
    url = url.strip()

    try:
        parsed = urlparse(url)
    except Exception:
        return URLValidationResult(
            is_valid=False,
            platform=Platform.UNKNOWN,
            video_id=None,
            normalised_url=None,
            error="Malformed URL — could not parse",
        )

    netloc = parsed.netloc.lower()

    if "youtube.com" in netloc or "youtu.be" in netloc:
        return validate_youtube_url(url)

    return URLValidationResult(
        is_valid=False,
        platform=Platform.UNKNOWN,
        video_id=None,
        normalised_url=None,
        error=f"Platform not supported: {netloc}",
    )
