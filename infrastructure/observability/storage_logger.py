"""
infrastructure/observability/storage_logger.py

Structured logging for all infrastructure operations.

Provides dedicated log methods for:
  - Artifact creation, deletion, copy
  - Cache hits, misses, registration
  - Job lifecycle events
  - Retention decisions

Every method enriches log records with structured fields compatible
with JSON log aggregation (Datadog, Loki, CloudWatch).

Future: Prometheus counter/metric emission can be added here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


class StorageLogger:
    """
    Structured logger for infrastructure operations.

    Wraps a standard Python logger with domain-specific methods that
    attach structured context via the ``extra`` dict.

    Usage:
        logger = StorageLogger("infrastructure.storage")
        logger.artifact_written(path=..., size_bytes=1024, sha256="...")
    """

    def __init__(self, name: str = "infrastructure.storage") -> None:
        self._logger = logging.getLogger(name)

    # ── Artifact events ──────────────────────────────────────────────

    def artifact_written(
        self,
        path: Path,
        size_bytes: int,
        sha256: str,
        duration_ms: float,
    ) -> None:
        self._logger.info(
            f"Artifact written: {path.name} ({size_bytes} bytes, {duration_ms}ms)",
            extra={
                "infra_event": "artifact_written",
                "file_path": str(path),
                "file_size_bytes": size_bytes,
                "sha256": sha256,
                "write_duration_ms": duration_ms,
            },
        )

    def artifact_deleted(
        self,
        path: Path,
        size_bytes: int,
    ) -> None:
        self._logger.info(
            f"Artifact deleted: {path.name}",
            extra={
                "infra_event": "artifact_deleted",
                "file_path": str(path),
                "file_size_bytes": size_bytes,
            },
        )

    def artifact_copied(
        self,
        src: Path,
        dest: Path,
        size_bytes: int,
    ) -> None:
        self._logger.info(
            f"Artifact copied: {src.name} → {dest.name}",
            extra={
                "infra_event": "artifact_copied",
                "src_path": str(src),
                "dest_path": str(dest),
                "file_size_bytes": size_bytes,
            },
        )

    def artifact_registered(
        self,
        video_id: str,
        artifact_type: str,
        file_path: str,
        size_bytes: Optional[int] = None,
    ) -> None:
        self._logger.info(
            f"Artifact registered: {artifact_type} for {video_id[:12]}...",
            extra={
                "infra_event": "artifact_registered",
                "video_id": video_id,
                "artifact_type": artifact_type,
                "file_path": file_path,
                "file_size_bytes": size_bytes,
            },
        )

    # ── Cache events ─────────────────────────────────────────────────

    def cache_hit(
        self,
        key: str,
        video_id: str,
        source: str = "url",
    ) -> None:
        self._logger.info(
            f"Cache HIT: {key} → {video_id[:12]}... ({source})",
            extra={
                "infra_event": "cache_hit",
                "cache_key": key,
                "video_id": video_id,
                "cache_source": source,
            },
        )

    def cache_miss(
        self,
        key: str,
        source: str = "url",
    ) -> None:
        self._logger.info(
            f"Cache MISS: {key} ({source})",
            extra={
                "infra_event": "cache_miss",
                "cache_key": key,
                "cache_source": source,
            },
        )

    def cache_register(
        self,
        key: str,
        video_id: str,
    ) -> None:
        self._logger.info(
            f"Cache REGISTER: {key} → {video_id[:12]}...",
            extra={
                "infra_event": "cache_register",
                "cache_key": key,
                "video_id": video_id,
            },
        )

    # ── Job lifecycle events ─────────────────────────────────────────

    def job_created(
        self,
        video_id: str,
        source_type: str,
        source_url: Optional[str] = None,
    ) -> None:
        self._logger.info(
            f"Job created: {video_id[:12]}... ({source_type})",
            extra={
                "infra_event": "job_created",
                "video_id": video_id,
                "source_type": source_type,
                "source_url": source_url,
            },
        )

    def job_reused(self, video_id: str) -> None:
        self._logger.info(
            f"Job reused: {video_id[:12]}... (existing job found)",
            extra={
                "infra_event": "job_reused",
                "video_id": video_id,
            },
        )

    def job_updated(
        self,
        video_id: str,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        self._logger.info(
            f"Job updated: {video_id[:12]}... → {status}",
            extra={
                "infra_event": "job_updated",
                "video_id": video_id,
                "job_status": status,
                "error_message": error,
            },
        )

    def job_deleted(self, video_id: str) -> None:
        self._logger.info(
            f"Job deleted: {video_id[:12]}...",
            extra={
                "infra_event": "job_deleted",
                "video_id": video_id,
            },
        )

    def clips_saved(self, video_id: str, count: int) -> None:
        self._logger.info(
            f"Clip candidates saved: {count} for {video_id[:12]}...",
            extra={
                "infra_event": "clips_saved",
                "video_id": video_id,
                "clip_count": count,
            },
        )

    # ── Generic ──────────────────────────────────────────────────────

    def info(self, message: str, **extra: object) -> None:
        """Generic info log with structured extras."""
        self._logger.info(message, extra={"infra_event": "generic", **extra})

    def warning(self, message: str, **extra: object) -> None:
        """Generic warning log with structured extras."""
        self._logger.warning(message, extra=extra)

    def error(self, message: str, exc_info: bool = False, **extra: object) -> None:
        """Generic error log with structured extras."""
        self._logger.error(message, extra=extra, exc_info=exc_info)

    def debug(self, message: str, **extra: object) -> None:
        """Generic debug log with structured extras."""
        self._logger.debug(message, extra=extra)


# Module-level default
default_storage_logger = StorageLogger()
