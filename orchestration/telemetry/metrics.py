"""
orchestration/telemetry/metrics.py

Pipeline and task metrics collection for STUDIO-Horizon.

Provides:
  - TaskMetricsCollector: in-memory counters and histograms per task stage
  - Queue latency tracking
  - Throughput measurements
  - Future export to Prometheus/OpenTelemetry

Design:
  Metrics are stored in thread-safe dictionaries keyed by task name.
  This is a simple but production-viable approach for single-process
  metrics collection. In distributed deployments, a proper metrics
  backend (Prometheus counter/metric families) replaces this.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineMetrics:
    """
    Aggregate metrics for one pipeline stage or task.

    All fields are thread-safe via the collector's lock.
    """

    total_runs: int = 0
    total_success: int = 0
    total_failures: int = 0
    total_retries: int = 0
    total_duration_ms: float = 0.0
    min_duration_ms: float = float("inf")
    max_duration_ms: float = 0.0
    total_queue_latency_ms: float = 0.0

    @property
    def avg_duration_ms(self) -> float:
        if self.total_runs == 0:
            return 0.0
        return self.total_duration_ms / self.total_runs

    @property
    def success_rate(self) -> float:
        if self.total_runs == 0:
            return 1.0
        return self.total_success / self.total_runs

    @property
    def avg_queue_latency_ms(self) -> float:
        if self.total_runs == 0:
            return 0.0
        return self.total_queue_latency_ms / self.total_runs

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "total_success": self.total_success,
            "total_failures": self.total_failures,
            "total_retries": self.total_retries,
            "total_duration_ms": round(self.total_duration_ms, 1),
            "avg_duration_ms": round(self.avg_duration_ms, 1),
            "min_duration_ms": round(self.min_duration_ms, 1) if self.min_duration_ms != float("inf") else 0.0,
            "max_duration_ms": round(self.max_duration_ms, 1),
            "success_rate": round(self.success_rate, 4),
            "avg_queue_latency_ms": round(self.avg_queue_latency_ms, 1),
        }


class TaskMetricsCollector:
    """
    Thread-safe in-memory metrics collector for Celery tasks.

    Usage:
        collector = TaskMetricsCollector()
        collector.record_run("transcription", success=True, duration_ms=1234.5)
        metrics = collector.get_metrics("transcription")
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: dict[str, PipelineMetrics] = defaultdict(PipelineMetrics)

    def record_run(
        self,
        task_name: str,
        success: bool,
        duration_ms: float,
        retries: int = 0,
        queue_latency_ms: float = 0.0,
    ) -> None:
        """Record a single task execution."""
        with self._lock:
            m = self._metrics[task_name]
            m.total_runs += 1
            if success:
                m.total_success += 1
            else:
                m.total_failures += 1
            m.total_retries += retries
            m.total_duration_ms += duration_ms
            m.min_duration_ms = min(m.min_duration_ms, duration_ms)
            m.max_duration_ms = max(m.max_duration_ms, duration_ms)
            m.total_queue_latency_ms += queue_latency_ms

    def get_metrics(self, task_name: str) -> PipelineMetrics | None:
        """Get metrics for a specific task."""
        with self._lock:
            return self._metrics.get(task_name)

    def all_metrics(self) -> dict[str, dict[str, Any]]:
        """Get metrics for all tasks as serializable dicts."""
        with self._lock:
            return {
                name: m.to_dict()
                for name, m in self._metrics.items()
            }

    def reset(self, task_name: str | None = None) -> None:
        """Reset metrics for a task (or all tasks if None)."""
        with self._lock:
            if task_name:
                self._metrics.pop(task_name, None)
            else:
                self._metrics.clear()


# Module-level default instance
default_task_metrics = TaskMetricsCollector()


def increment_task_counter(task_name: str, success: bool) -> None:
    """Convenience: increment task run counter."""
    default_task_metrics.record_run(task_name, success=success, duration_ms=0.0)


def record_task_duration(task_name: str, duration_ms: float, success: bool) -> None:
    """Convenience: record task duration."""
    default_task_metrics.record_run(task_name, success=success, duration_ms=duration_ms)


def record_queue_latency(task_name: str, latency_ms: float) -> None:
    """Convenience: record queue latency."""
    default_task_metrics.record_run(
        task_name, success=True, duration_ms=0.0, queue_latency_ms=latency_ms
    )
