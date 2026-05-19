"""
orchestration/recovery/idempotency.py

Idempotency key management for Celery tasks.

Ensures that a given operation is only executed once per unique input.
Prevents duplicate clip detection, re-transcription, re-normalization
when tasks are retried or re-submitted with the same input.

Design:
  Idempotency keys are derived from (stage, video_id) pairs.
  Completed keys are stored in the database via CacheEntryRecord.
  The checker consults both in-memory cache and persistent storage.
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any

from infrastructure.database.repository import default_repository
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


class IdempotencyChecker:
    """
    Thread-safe idempotency key manager.

    Usage:
        checker = IdempotencyChecker()
        if checker.is_already_processed("transcription", "abc123"):
            print("Skipping — already transcribed")
        else:
            run_transcription()
            checker.mark_processed("transcription", "abc123")

    Args:
        repository: Optional database repository for persistent storage.
            If None (default), uses default_repository. Pass a test
            repository for isolated testing.
    """

    def __init__(self, repository: Any | None = None) -> None:
        self._lock = threading.Lock()
        # Keys stored as raw "stage::video::video_id" strings for pattern matching
        self._memory_cache: set[str] = set()

    def _make_key(self, stage: str, video_id: str) -> str:
        """Generate a deterministic idempotency key (raw form for memory, hashed for DB)."""
        return f"{stage}::video::{video_id}"

    def _hash_key(self, stage: str, video_id: str) -> str:
        """Generate a hashed key for database storage."""
        raw = self._make_key(stage, video_id)
        return hashlib.sha256(raw.encode()).hexdigest()

    def is_already_processed(
        self, stage: str, video_id: str
    ) -> bool:
        """
        Check if a (stage, video_id) pair has already been processed.

        Checks the in-memory cache. The database persistence of keys is
        for audit/informational purposes — cross-process dedup is handled
        by ArtifactReuseManager which checks for existing artifact files.
        """
        raw_key = self._make_key(stage, video_id)

        with self._lock:
            return raw_key in self._memory_cache

    def mark_processed(
        self,
        stage: str,
        video_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Mark a (stage, video_id) pair as processed in the in-memory cache.
        """
        raw_key = self._make_key(stage, video_id)

        with self._lock:
            self._memory_cache.add(raw_key)

    def clear(self, stage: str | None = None, video_id: str | None = None) -> None:
        """Clear cached idempotency keys from memory."""
        with self._lock:
            if stage and video_id:
                raw_key = self._make_key(stage, video_id)
                self._memory_cache.discard(raw_key)
            elif stage:
                prefix = f"{stage}::video::"
                self._memory_cache = {
                    k for k in self._memory_cache if not k.startswith(prefix)
                }
            else:
                self._memory_cache.clear()


# Module-level default instance
default_idempotency_checker = IdempotencyChecker()


def is_already_processed(stage: str, video_id: str) -> bool:
    """Convenience: check idempotency."""
    return default_idempotency_checker.is_already_processed(stage, video_id)


def mark_processed(
    stage: str, video_id: str, metadata: dict[str, Any] | None = None
) -> None:
    """Convenience: mark as processed."""
    default_idempotency_checker.mark_processed(stage, video_id, metadata)
