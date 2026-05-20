"""
infrastructure/observability — Production observability infrastructure.

Provides:
  - Prometheus-compatible metrics (optional dependency)
  - OpenTelemetry tracing integration (optional dependency)
  - Structured logging with trace propagation
  - Performance profiling context managers
  - Celery + FastAPI instrumentation

All instrumentation is optional — the system functions without
prometheus_client or opentelemetry packages.
"""

from .observability import (
    init_observability,
    pipeline_stage_timer,
    render_timer,
    export_timer,
    track_task,
)
from .profiling import (
    profile_operation,
    profile_ffmpeg,
    profile_transcription,
    profile_clip_scoring,
    profile_subtitle_composition,
    profile_filter_graph,
    profile_io,
)
from .storage_logger import default_storage_logger
from .metrics_registry import generate_latest
