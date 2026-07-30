"""
infrastructure/observability/metrics_registry.py

Prometheus-compatible metrics registry for the STUDIO-Horizon platform.

Defines all production metrics in a single authoritative location.
Gracefully degrades to no-op when prometheus_client is not installed.

Metric naming convention:
  horizon_{domain}_{name}_{unit}
  e.g. horizon_pipeline_stage_duration_seconds

Labels follow a consistent schema for aggregatable querying.
"""

from __future__ import annotations

import threading
from typing import Any, Callable

_PROMETHEUS_AVAILABLE: bool = False
_PromCounter: Any = None
_PromGauge: Any = None
_PromHistogram: Any = None

try:
    from prometheus_client import Counter as _PromCounter
    from prometheus_client import Gauge as _PromGauge
    from prometheus_client import Histogram as _PromHistogram
    from prometheus_client import generate_latest as _generate_latest
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _generate_latest = None


def generate_latest() -> bytes | None:
    """Return Prometheus exposition format, or None if unavailable."""
    if _PROMETHEUS_AVAILABLE and _generate_latest is not None:
        return _generate_latest()
    return None


# ── No-op metric types ──────────────────────────────────────────────────────


class _NoopMetric:
    """No-op metric that accepts the prometheus_client API without recording."""

    __slots__ = ("_name", "_description", "_labelnames")

    def __init__(self, name: str, description: str = "", labelnames: tuple[str, ...] = ()) -> None:
        self._name = name
        self._description = description
        self._labelnames = labelnames

    def labels(self, **labels: str) -> _NoopMetric:
        return self

    def inc(self, amount: float = 1) -> None:
        pass

    def dec(self, amount: float = 1) -> None:
        pass

    def set(self, value: float) -> None:
        pass

    def observe(self, amount: float) -> None:
        pass


# ── Metric factory ──────────────────────────────────────────────────────────


def _create_counter(name: str, description: str = "", labelnames: tuple[str, ...] = ()) -> _PromCounter | _NoopMetric:
    if _PROMETHEUS_AVAILABLE and _PromCounter is not None:
        return _PromCounter(name, description, list(labelnames))
    return _NoopMetric(name, description, labelnames)


def _create_gauge(name: str, description: str = "", labelnames: tuple[str, ...] = ()) -> _PromGauge | _NoopMetric:
    if _PROMETHEUS_AVAILABLE and _PromGauge is not None:
        return _PromGauge(name, description, list(labelnames))
    return _NoopMetric(name, description, labelnames)


def _create_histogram(
    name: str,
    description: str = "",
    labelnames: tuple[str, ...] = (),
    buckets: tuple[float, ...] = (),
) -> _PromHistogram | _NoopMetric:
    kwargs: dict[str, Any] = {"name": name, "documentation": description, "labelnames": list(labelnames)}

    if _PROMETHEUS_AVAILABLE and _PromHistogram is not None:
        if buckets:
            kwargs["buckets"] = buckets
        return _PromHistogram(**kwargs)
    return _NoopMetric(name, description, labelnames)


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline stage metrics
# ═══════════════════════════════════════════════════════════════════════════

pipeline_stage_duration_seconds = _create_histogram(
    "horizon_pipeline_stage_duration_seconds",
    "Duration of each pipeline stage",
    labelnames=("stage", "video_id", "success"),
    buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)

pipeline_stage_success_total = _create_counter(
    "horizon_pipeline_stage_success_total",
    "Successful completions per pipeline stage",
    labelnames=("stage",),
)

pipeline_stage_failure_total = _create_counter(
    "horizon_pipeline_stage_failure_total",
    "Failed completions per pipeline stage",
    labelnames=("stage", "error_type"),
)

pipeline_total_duration_seconds = _create_histogram(
    "horizon_pipeline_total_duration_seconds",
    "End-to-end pipeline duration per video",
    labelnames=("video_id", "success"),
    buckets=(10, 30, 60, 120, 300, 600, 1800, 3600, 7200),
)

# ═══════════════════════════════════════════════════════════════════════════
# Celery task metrics
# ═══════════════════════════════════════════════════════════════════════════

task_duration_seconds = _create_histogram(
    "horizon_task_duration_seconds",
    "Celery task execution duration",
    labelnames=("task_name", "stage", "success"),
    buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600),
)

task_running = _create_gauge(
    "horizon_task_running",
    "Number of tasks currently executing",
    labelnames=("task_name", "stage"),
)

task_retries_total = _create_counter(
    "horizon_task_retries_total",
    "Total task retry attempts",
    labelnames=("task_name", "stage"),
)

task_queue_wait_seconds = _create_histogram(
    "horizon_task_queue_wait_seconds",
    "Time tasks spend waiting in the queue before execution",
    labelnames=("task_name", "queue"),
    buckets=(0.1, 0.5, 1, 5, 10, 30, 60, 120, 300),
)

# ═══════════════════════════════════════════════════════════════════════════
# HTTP / API metrics
# ═══════════════════════════════════════════════════════════════════════════

http_request_duration_seconds = _create_histogram(
    "horizon_http_request_duration_seconds",
    "HTTP request duration",
    labelnames=("method", "path", "status_code"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

http_requests_total = _create_counter(
    "horizon_http_requests_total",
    "Total HTTP requests",
    labelnames=("method", "path", "status_code"),
)

http_errors_total = _create_counter(
    "horizon_http_errors_total",
    "HTTP error responses by status code",
    labelnames=("method", "path", "status_code"),
)

# ═══════════════════════════════════════════════════════════════════════════
# Render metrics
# ═══════════════════════════════════════════════════════════════════════════

render_duration_seconds = _create_histogram(
    "horizon_render_duration_seconds",
    "Single clip render duration",
    labelnames=("profile", "success"),
    buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1800),
)

render_output_bytes = _create_histogram(
    "horizon_render_output_bytes",
    "Rendered clip output file size",
    labelnames=("profile",),
    buckets=(1_000_000, 5_000_000, 10_000_000, 50_000_000, 100_000_000, 500_000_000),
)

render_success_total = _create_counter(
    "horizon_render_success_total",
    "Successful renders per profile",
    labelnames=("profile",),
)

render_failure_total = _create_counter(
    "horizon_render_failure_total",
    "Failed renders per profile",
    labelnames=("profile", "error_type"),
)

# ═══════════════════════════════════════════════════════════════════════════
# Export metrics
# ═══════════════════════════════════════════════════════════════════════════

export_duration_seconds = _create_histogram(
    "horizon_export_duration_seconds",
    "Export stage duration",
    labelnames=("profile", "success"),
    buckets=(1, 5, 10, 30, 60, 120, 300, 600),
)

export_output_bytes = _create_histogram(
    "horizon_export_output_bytes",
    "Total exported output size",
    labelnames=("profile",),
    buckets=(1_000_000, 10_000_000, 100_000_000, 500_000_000, 1_000_000_000),
)

export_success_total = _create_counter(
    "horizon_export_success_total",
    "Successful exports per profile",
    labelnames=("profile",),
)

export_failure_total = _create_counter(
    "horizon_export_failure_total",
    "Failed exports per profile",
    labelnames=("profile", "error_type"),
)

# ═══════════════════════════════════════════════════════════════════════════
# Artifact metrics
# ═══════════════════════════════════════════════════════════════════════════

artifact_registered_total = _create_counter(
    "horizon_artifact_registered_total",
    "Artifacts registered by type",
    labelnames=("artifact_type",),
)

artifact_storage_bytes = _create_gauge(
    "horizon_artifact_storage_bytes",
    "Current storage usage by artifact type",
    labelnames=("artifact_type",),
)

# ═══════════════════════════════════════════════════════════════════════════
# Cache metrics
# ═══════════════════════════════════════════════════════════════════════════

cache_hits_total = _create_counter(
    "horizon_cache_hits_total",
    "Cache hits by source",
    labelnames=("source",),
)

cache_misses_total = _create_counter(
    "horizon_cache_misses_total",
    "Cache misses by source",
    labelnames=("source",),
)

# ═══════════════════════════════════════════════════════════════════════════
# Worker metrics
# ═══════════════════════════════════════════════════════════════════════════

worker_tasks_completed_total = _create_counter(
    "horizon_worker_tasks_completed_total",
    "Tasks completed per worker",
    labelnames=("worker_hostname", "task_name"),
)

worker_heartbeat_seconds = _create_gauge(
    "horizon_worker_heartbeat_seconds",
    "Last worker heartbeat timestamp (Unix epoch)",
    labelnames=("worker_hostname",),
)

# ═══════════════════════════════════════════════════════════════════════════
# Helper: timing context manager
# ═══════════════════════════════════════════════════════════════════════════

import time
from contextlib import contextmanager
from typing import Generator


@contextmanager
def measure_duration(histogram: Any, label_values: dict[str, str]) -> Generator[Callable[[], float], None, None]:
    """
    Context manager that records duration to a histogram.

    Usage:
        with measure_duration(render_duration_seconds, {"profile": "tiktok", "success": "true"}):
            do_work()
    """
    start = time.monotonic()
    try:
        yield lambda: (time.monotonic() - start) * 1000
    finally:
        elapsed = time.monotonic() - start
        histogram.labels(**label_values).observe(elapsed)
