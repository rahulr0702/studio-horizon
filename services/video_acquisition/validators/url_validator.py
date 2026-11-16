"""
validators/url_validator.py

Validates and classifies incoming source URLs before any network call.

Design decisions:
- Pure functions, no I/O. Fast and testable.
- Strict host allowlisting: lookalike domains such as ``youtube.com.evil``
  are never treated as YouTube.
- Returns structured results rather than raising directly - callers decide
  whether to raise or log.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from urllib.parse import parse_qs, urlparse

from infrastructure.config import default_infra_config as cfg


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


_YOUTUBE_VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")
_ALLOWED_HOSTS = {host.lower() for host in cfg.ALLOWED_YOUTUBE_HOSTS}


def _parse_url(url: str):
    """Parse a URL, adding https when the scheme is omitted."""
    raw = url.strip()
    parsed = urlparse(raw)
    if not parsed.scheme:
        parsed = urlparse("https://" + raw)
    return parsed


def _invalid(url: str, error: str) -> URLValidationResult:
    return URLValidationResult(
        is_valid=False,
        platform=Platform.UNKNOWN,
        video_id=None,
        normalised_url=None,
        error=error,
    )


def validate_youtube_url(url: str) -> URLValidationResult:
    """Validate a YouTube URL and extract the 11-character video id.

    Returns a URLValidationResult; never raises.
    """
    if not url or not url.strip():
        return _invalid(url, "Empty URL provided")

    try:
        parsed = _parse_url(url)
    except Exception:
        return _invalid(url, "Malformed URL - could not parse")

    if parsed.scheme.lower() not in ("http", "https"):
        return _invalid(url, "Only http and https URLs are supported")
    if parsed.username or parsed.password:
        return _invalid(url, "URLs with embedded credentials are not supported")

    host = (parsed.hostname or "").lower().rstrip(".")
    if host not in _ALLOWED_HOSTS:
        return _invalid(url, f"Not a YouTube host: {host or 'missing host'}")

    path_parts = [part for part in parsed.path.split("/") if part]
    video_id: Optional[str] = None

    if host in ("youtu.be", "www.youtu.be"):
        if path_parts:
            video_id = path_parts[0]
    elif path_parts:
        first = path_parts[0].lower()
        if first == "watch":
            values = parse_qs(parsed.query).get("v", [])
            video_id = values[0] if values else None
        elif first in ("embed", "shorts", "live", "v") and len(path_parts) >= 2:
            video_id = path_parts[1]
        elif first == "watch" and "v" in parse_qs(parsed.query):
            video_id = parse_qs(parsed.query)["v"][0]

    if not video_id or not _YOUTUBE_VIDEO_ID_RE.match(video_id):
        return _invalid(url, f"URL does not contain a valid YouTube video id: {url!r}")

    normalised = f"https://www.youtube.com/watch?v={video_id}"
    return URLValidationResult(
        is_valid=True,
        platform=Platform.YOUTUBE,
        video_id=video_id,
        normalised_url=normalised,
        error=None,
    )


def classify_url(url: str) -> URLValidationResult:
    """Classify a source URL. Currently supports YouTube only."""
    if not url or not url.strip():
        return _invalid(url, "Empty URL provided")

    try:
        parsed = _parse_url(url)
    except Exception:
        return _invalid(url, "Malformed URL - could not parse")

    host = (parsed.hostname or "").lower().rstrip(".")
    if host in _ALLOWED_HOSTS:
        return validate_youtube_url(url)

    return _invalid(url, f"Platform not supported: {host or 'unknown'}")
