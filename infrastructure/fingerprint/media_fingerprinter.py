"""
infrastructure/fingerprint/media_fingerprinter.py

Deterministic media identity layer for content-addressed artifact management.

Provides canonical identifiers for media sources based on:

  - URL normalization (YouTube → canonical form → SHA-256)
  - Fast content fingerprinting (first N bytes + file size → SHA-256)
  - Full content hashing (for integrity verification)

These identifiers enable:

  - Duplicate detection (same URL → same video_id)
  - Cache validation (same content → same fingerprint)
  - Cross-session artifact reuse
  - Future vector-search integration for semantic dedup
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ..config import InfrastructureConfig, default_infra_config


class MediaFingerprinter:
    """
    Produces deterministic identifiers for media sources.

    Usage:
        fp = MediaFingerprinter()
        vid = fp.canonical_video_id("https://youtu.be/dQw4w9WgXcQ")
        # → "a1b2c3d4e5f6..." (SHA-256 of normalized URL)
    """

    def __init__(self, config: InfrastructureConfig = default_infra_config) -> None:
        self._config = config

    # ── URL Fingerprinting ───────────────────────────────────────────

    def normalize_url(self, url: str) -> Optional[str]:
        """
        Normalize a media URL to a canonical form.

        Currently supports YouTube. Returns None for unrecognized URLs.

        YouTube normalization:
          - Extracts video ID from various URL formats
          - Returns canonical "https://www.youtube.com/watch?v={id}"
          - Drops tracking parameters (list, index, si, feature)
        """
        stripped = url.strip()
        if not stripped:
            return None

        parsed = urlparse(stripped)
        # Handle URLs without scheme
        if not parsed.scheme:
            parsed = urlparse(f"https://{stripped}")

        host = parsed.hostname or ""

        # YouTube
        if "youtube.com" in host or "youtu.be" in host:
            return self._normalize_youtube(parsed, stripped)

        return None

    def _normalize_youtube(self, parsed: urlparse, raw_url: str) -> Optional[str]:
        """Extract canonical YouTube URL from various formats."""
        video_id: Optional[str] = None

        # youtu.be/{id}
        if "youtu.be" in (parsed.hostname or ""):
            video_id = parsed.path.strip("/").split("/")[0] if parsed.path else None

        # youtube.com/watch?v={id}
        elif parsed.path.startswith("/watch"):
            params = parse_qs(parsed.query)
            ids = params.get("v", [])
            video_id = ids[0] if ids else None

        # youtube.com/embed/{id}
        elif "/embed/" in parsed.path:
            video_id = parsed.path.split("/embed/")[-1].split("/")[0]

        # youtube.com/shorts/{id}
        elif "/shorts/" in parsed.path:
            video_id = parsed.path.split("/shorts/")[-1].split("/")[0]

        if not video_id or not re.match(r"^[a-zA-Z0-9_-]{11}$", video_id):
            return None

        return f"https://www.youtube.com/watch?v={video_id}"

    def fingerprint_url(self, url: str) -> Optional[str]:
        """
        Compute a deterministic SHA-256 fingerprint for a media URL.

        Returns None if the URL cannot be normalized.
        """
        normalized = self.normalize_url(url)
        if normalized is None:
            return None
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    # ── Content Fingerprinting ───────────────────────────────────────

    def fingerprint_file(
        self,
        path: Path,
        fast: bool = True,
    ) -> Optional[str]:
        """
        Compute a content fingerprint for a media file.

        Fast mode (default): reads first N bytes (configurable via
        FINGERPRINT_READ_SIZE) + file size. This is sufficient for
        cache validation and duplicate detection without reading
        entire multi-GB video files.

        Full mode: SHA-256 of entire file (slower but cryptographically
        authoritative).

        Returns None if the file doesn't exist.
        """
        if not path.exists() or path.stat().st_size == 0:
            return None

        file_size = path.stat().st_size

        if fast:
            return self._fast_fingerprint(path, file_size)
        else:
            return self._full_fingerprint(path)

    def _fast_fingerprint(self, path: Path, file_size: int) -> str:
        """Fast fingerprint: first N bytes + file size."""
        read_size = min(self._config.FINGERPRINT_READ_SIZE, file_size)
        h = hashlib.sha256()
        with open(path, "rb") as f:
            h.update(f.read(read_size))
        h.update(str(file_size).encode("utf-8"))
        return h.hexdigest()

    def _full_fingerprint(self, path: Path) -> str:
        """Full SHA-256 of entire file."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    # ── Canonical Video ID ───────────────────────────────────────────

    def canonical_video_id(self, source: str) -> Optional[str]:
        """
        Produce a deterministic canonical video ID from a URL.

        This replaces random UUIDs with content-addressed identifiers.
        Same URL always produces the same video_id.
        """
        return self.fingerprint_url(source)

    def canonical_local_id(self, path: Path) -> Optional[str]:
        """
        Produce a deterministic video ID for a local file.
        """
        return self.fingerprint_file(path, fast=True)


# Module-level default
default_fingerprinter = MediaFingerprinter()
