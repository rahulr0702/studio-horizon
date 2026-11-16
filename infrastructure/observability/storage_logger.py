"""
infrastructure/observability/storage_logger.py

Structured logging for all infrastructure operations.

Provides dedicated log methods for:
  - Artifact creation, deletion, copy
  - Cache hits, misses, registration
  - Job lifecycle events
  - Retention decisions
  - Task lifecycle events

Every method enriches log records with structured fields compatible
with JSON log aggregation (Datadog, Loki, CloudWatch).

Prometheus metric recording is integrated into storage events —
artifact_registered increments horizon_artifact_registered_total,
cache_hit/miss increment horizon_cache_hits_total/misses_total, etc.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


# LogRecord attributes that an ``extra`` key must not overwrite.
_RESERVED = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def _flat(extra: dict) -> dict:
    """Accept both ``info(msg, video_id=...)`` and the widely used
    ``info(msg, extra={"video_id": ...})``: nested fields become top-level
    structured fields instead of one opaque ``extra`` value."""
    fields = dict(extra)
    nested = fields.pop("extra", None)
    if isinstance(nested, dict):
        fields = {**nested, **fields}
    elif nested is not None:
        fields["extra"] = nested
    return {(f"field_{k}" if k in _RESERVED else k): v for k, v in fields.items()}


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

    def _enrich(self, extra: dict) -> dict:
        """Enrich log extras with trace context if available."""
        try:
            from opentelemetry import trace as _otel_trace
            span = _otel_trace.get_current_span()
            if span is not None and span.get_span_context() is not None:
                ctx = span.get_span_context()
                extra.setdefault("trace_id", hex(ctx.trace_id) if ctx.trace_id else "")
                extra.setdefault("span_id", hex(ctx.span_id) if ctx.span_id else "")
        except Exception:
            pass
        return extra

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
            extra=self._enrich({
                "infra_event": "artifact_written",
                "file_path": str(path),
                "file_size_bytes": size_bytes,
                "sha256": sha256,
                "write_duration_ms": duration_ms,
            }),
        )

    def artifact_deleted(
        self,
        path: Path,
        size_bytes: int,
    ) -> None:
        self._logger.info(
            f"Artifact deleted: {path.name}",
            extra=self._enrich({
                "infra_event": "artifact_deleted",
                "file_path": str(path),
                "file_size_bytes": size_bytes,
            }),
        )

    def artifact_copied(
        self,
        src: Path,
        dest: Path,
        size_bytes: int,
    ) -> None:
        self._logger.info(
            f"Artifact copied: {src.name} → {dest.name}",
            extra=self._enrich({
                "infra_event": "artifact_copied",
                "src_path": str(src),
                "dest_path": str(dest),
                "file_size_bytes": size_bytes,
            }),
        )

    def artifact_registered(
        self,
        video_id: str,
        artifact_type: str,
        file_path: str,
        size_bytes: Optional[int] = None,
    ) -> None:
        # Record Prometheus metric
        try:
            from ..observability.metrics_registry import artifact_registered_total
            artifact_registered_total.labels(artifact_type=artifact_type).inc()
            if size_bytes:
                from ..observability.metrics_registry import artifact_storage_bytes
                artifact_storage_bytes.labels(artifact_type=artifact_type).set(size_bytes)
        except Exception:
            pass

        self._logger.info(
            f"Artifact registered: {artifact_type} for {video_id[:12]}...",
            extra=self._enrich({
                "infra_event": "artifact_registered",
                "video_id": video_id,
                "artifact_type": artifact_type,
                "file_path": file_path,
                "file_size_bytes": size_bytes,
            }),
        )

    # ── Cache events ─────────────────────────────────────────────────

    def cache_hit(
        self,
        key: str,
        video_id: str,
        source: str = "url",
    ) -> None:
        # Record Prometheus metric
        try:
            from ..observability.metrics_registry import cache_hits_total
            cache_hits_total.labels(source=source).inc()
        except Exception:
            pass

        self._logger.info(
            f"Cache HIT: {key} → {video_id[:12]}... ({source})",
            extra=self._enrich({
                "infra_event": "cache_hit",
                "cache_key": key,
                "video_id": video_id,
                "cache_source": source,
            }),
        )

    def cache_miss(
        self,
        key: str,
        source: str = "url",
    ) -> None:
        # Record Prometheus metric
        try:
            from ..observability.metrics_registry import cache_misses_total
            cache_misses_total.labels(source=source).inc()
        except Exception:
            pass

        self._logger.info(
            f"Cache MISS: {key} ({source})",
            extra=self._enrich({
                "infra_event": "cache_miss",
                "cache_key": key,
                "cache_source": source,
            }),
        )

    def cache_register(
        self,
        key: str,
        video_id: str,
    ) -> None:
        self._logger.info(
            f"Cache REGISTER: {key} → {video_id[:12]}...",
            extra=self._enrich({
                "infra_event": "cache_register",
                "cache_key": key,
                "video_id": video_id,
            }),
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

    # ── Task lifecycle events ─────────────────────────────────────────

    def log_task_started(
        self,
        task_id: str,
        task_name: str,
        video_id: str,
        stage: str,
        **extra: object,
    ) -> None:
        self._logger.info(
            f"Task started: {task_name} [{stage}]",
            extra=self._enrich({
                "infra_event": "task_started",
                "task_id": task_id,
                "task_name": task_name,
                "video_id": video_id,
                "stage": stage,
                **extra,
            }),
        )

    def log_task_completed(
        self,
        task_id: str,
        task_name: str,
        video_id: str,
        stage: str,
        duration_ms: float | None = None,
        **extra: object,
    ) -> None:
        self._logger.info(
            f"Task completed: {task_name} [{stage}]",
            extra=self._enrich({
                "infra_event": "task_completed",
                "task_id": task_id,
                "task_name": task_name,
                "video_id": video_id,
                "stage": stage,
                "duration_ms": duration_ms,
                **extra,
            }),
        )

    def log_task_failed(
        self,
        task_id: str,
        task_name: str,
        video_id: str,
        error: str,
        error_type: str = "",
        stage: str = "",
        **extra: object,
    ) -> None:
        self._logger.error(
            f"Task failed: {task_name} [{stage}]: {error}",
            extra=self._enrich({
                "infra_event": "task_failed",
                "task_id": task_id,
                "task_name": task_name,
                "video_id": video_id,
                "error": error,
                "error_type": error_type,
                "stage": stage,
                **extra,
            }),
        )

    def log_task_retried(
        self,
        task_id: str,
        task_name: str,
        video_id: str,
        error: str,
        attempt: int = 0,
        max_retries: int = 0,
        stage: str = "",
        **extra: object,
    ) -> None:
        self._logger.warning(
            f"Task retry {attempt}/{max_retries}: {task_name} [{stage}]: {error}",
            extra=self._enrich({
                "infra_event": "task_retried",
                "task_id": task_id,
                "task_name": task_name,
                "video_id": video_id,
                "error": error,
                "attempt": attempt,
                "max_retries": max_retries,
                "stage": stage,
                **extra,
            }),
        )

    def log_job_state_change(
        self,
        video_id: str,
        previous_state: str,
        new_state: str,
        reason: str = "",
        error: str | None = None,
        metrics: dict | None = None,
        **extra: object,
    ) -> None:
        self._logger.info(
            f"Job state: {previous_state} → {new_state} ({reason})",
            extra=self._enrich({
                "infra_event": "job_state_change",
                "video_id": video_id,
                "previous_state": previous_state,
                "new_state": new_state,
                "reason": reason,
                "error": error,
                "metrics": metrics,
                **extra,
            }),
        )

    # ── Generic ──────────────────────────────────────────────────────

    def info(self, message: str, **extra: object) -> None:
        """Generic info log with structured extras."""
        self._logger.info(message, extra=self._enrich({"infra_event": "generic", **_flat(extra)}))

    def warning(self, message: str, **extra: object) -> None:
        """Generic warning log with structured extras."""
        self._logger.warning(message, extra=self._enrich(_flat(extra)))

    def error(self, message: str, exc_info: bool = False, **extra: object) -> None:
        """Generic error log with structured extras."""
        self._logger.error(message, extra=self._enrich(_flat(extra)), exc_info=exc_info)

    def debug(self, message: str, **extra: object) -> None:
        """Generic debug log with structured extras."""
        self._logger.debug(message, extra=self._enrich(_flat(extra)))


# Module-level default
default_storage_logger = StorageLogger()
