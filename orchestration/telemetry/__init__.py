"""
orchestration/telemetry/__init__.py

Observability and telemetry for the orchestration layer.

Provides:
  - Pipeline metrics (queue latency, execution time, throughput)
  - Task-level instrumentation
  - Future-compatible with Prometheus, Grafana, OpenTelemetry

Design:
  Metrics are collected in-memory via counters and histograms.
  In production, these are exported to Prometheus via a metrics endpoint
  or pushed via OpenTelemetry exporters.
"""

from __future__ import annotations

from .metrics import (
    PipelineMetrics,
    TaskMetricsCollector,
    default_task_metrics,
    increment_task_counter,
    record_task_duration,
    record_queue_latency,
)
from .instrumentation import (
    instrument_task,
    task_timed,
)

__all__ = [
    "PipelineMetrics",
    "TaskMetricsCollector",
    "default_task_metrics",
    "increment_task_counter",
    "record_task_duration",
    "record_queue_latency",
    "instrument_task",
    "task_timed",
]
