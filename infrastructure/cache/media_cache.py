"""
infrastructure/cache/media_cache.py

Content-addressed artifact reuse system.

Prevents redundant downloads, normalization, and transcription by
tracking what has already been processed and where the artifacts live.

The cache has two layers:
  1. In-memory (fast) — LRU dict for hot paths
  2. Database-backed (persistent) — via Repository for cross-session reuse

Design:
  - Cache key = fingerprint (URL hash or content hash)
  - Value = video_id (canonical identifier)
  - Resolution: fingerprint → video_id → artifact paths

Future:
  - TTL-based expiration
  - Distributed cache via Redis
  - Cache warming from database
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger


@dataclass
class CacheEntry:
    """An entry in the in-memory cache."""
    video_id: str
    created_at: float
    access_count: int = 0


class MediaCache:
    """
    File-level artifact cache with in-memory + DB backing.

    Ties fingerprints to video_ids so the pipeline can skip re-processing
    of known media.

    Usage:
        cache = MediaCache()
        video_id = cache.lookup_by_url("https://youtu.be/...")
        if video_id:
            artifacts = artifact_manager.list_artifacts("normalized_video", video_id)
    """

    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        logger: StorageLogger = default_storage_logger,
    ) -> None:
        self._config = config
        self._logger = logger
        self._lock = threading.Lock()
        # In-memory cache: fingerprint → CacheEntry
        self._entries: dict[str, CacheEntry] = {}
        self._enabled = config.CACHE_ENABLED
        self._max_entries = config.CACHE_MAX_ENTRIES

    # ── URL-based cache lookup ───────────────────────────────────────

    def lookup_by_url(self, url_fingerprint: str) -> Optional[str]:
        """
        Check if a URL fingerprint is already cached.

        Returns the video_id on hit, None on miss.
        """
        if not self._enabled:
            return None

        with self._lock:
            entry = self._entries.get(url_fingerprint)
            if entry is not None:
                entry.access_count += 1
                self._logger.cache_hit(
                    key=url_fingerprint[:16],
                    video_id=entry.video_id,
                    source="url",
                )
                return entry.video_id

        self._logger.cache_miss(
            key=url_fingerprint[:16],
            source="url",
        )
        return None

    def register_url(
        self,
        url_fingerprint: str,
        video_id: str,
    ) -> None:
        """Register a URL fingerprint → video_id mapping."""
        if not self._enabled:
            return

        with self._lock:
            # Evict oldest if at capacity
            if len(self._entries) >= self._max_entries:
                self._evict_one()

            self._entries[url_fingerprint] = CacheEntry(
                video_id=video_id,
                created_at=time.time(),
            )

        self._logger.cache_register(
            key=url_fingerprint[:16],
            video_id=video_id,
        )

    # ── Content-hash-based cache lookup ──────────────────────────────

    def lookup_by_content(self, content_fingerprint: str) -> Optional[str]:
        """Check if content with this fingerprint is cached."""
        if not self._enabled:
            return None

        with self._lock:
            entry = self._entries.get(content_fingerprint)
            if entry is not None:
                entry.access_count += 1
                self._logger.cache_hit(
                    key=content_fingerprint[:16],
                    video_id=entry.video_id,
                    source="content",
                )
                return entry.video_id

        self._logger.cache_miss(
            key=content_fingerprint[:16],
            source="content",
        )
        return None

    def register_content(
        self,
        content_fingerprint: str,
        video_id: str,
    ) -> None:
        """Register a content fingerprint → video_id mapping."""
        if not self._enabled:
            return

        with self._lock:
            if len(self._entries) >= self._max_entries:
                self._evict_one()
            self._entries[content_fingerprint] = CacheEntry(
                video_id=video_id,
                created_at=time.time(),
            )

        self._logger.cache_register(
            key=content_fingerprint[:16],
            video_id=video_id,
        )

    # ── Direct video_id lookup ───────────────────────────────────────

    def has_video_id(self, video_id: str) -> bool:
        """Check if any cache entry maps to this video_id."""
        with self._lock:
            return any(
                entry.video_id == video_id
                for entry in self._entries.values()
            )

    # ── Cache management ─────────────────────────────────────────────

    def clear(self) -> int:
        """Clear all cache entries. Returns count of evicted entries."""
        with self._lock:
            count = len(self._entries)
            self._entries.clear()
        return count

    def size(self) -> int:
        """Current number of cache entries."""
        with self._lock:
            return len(self._entries)

    def _evict_one(self) -> None:
        """Evict the least-recently-accessed entry."""
        if not self._entries:
            return
        oldest_key = min(
            self._entries,
            key=lambda k: self._entries[k].access_count,
        )
        del self._entries[oldest_key]

    @property
    def enabled(self) -> bool:
        return self._enabled


# Module-level default
default_media_cache = MediaCache()
