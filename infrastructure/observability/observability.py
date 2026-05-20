"""
infrastructure/observability/observability.py

Central observability hub for the STUDIO-Horizon platform.

Coordinates:
  - Prometheus metrics collection (via metrics_registry)
  - OpenTelemetry tracing (via tracing module)
  - Structured logging enrichment (via storage_logger)
  - Performance profiling context managers

All instrumentation is optional — the system functions without
prometheus_client or opentelemetry packages.

Usage:
    from infrastructure.observability.observability import (
        init_observability,
        pipeline_stage_timer,
    )

    with pipeline_stage_timer("rendering", video_id="abc", success="true"):
        render_clip()
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Generator

from infrastructure.observability.storage_logger import default_storage_logger

from .metrics_registry import (
    measure_duration,
    pipeline_stage_duration_seconds,
    pipeline_stage_success_total,
    pipeline_stage_failure_total,
    render_duration_seconds,
    render_output_bytes,
    render_success_total,
    render_failure_total,
    export_duration_seconds,
    export_output_bytes,
    export_success_total,
    export_failure_total,
    task_duration_seconds,
    task_retries_total,
    task_running,
)
from .tracing import get_tracer, trace_stage


# ═══════════════════════════════════════════════════════════════════════════
# Initialization
# ═══════════════════════════════════════════════════════════════════════════

_observability_initialized: bool = False


def init_observability(
    service_name: str = "studio-horizon",
    otlp_endpoint: str | None = None,
) -> None:
    """
    Initialize all observability subsystems.

    Safe to call multiple times — subsequent calls are no-ops.

    Args:
        service_name: Service name for tracing and logging.
        otlp_endpoint: Optional OTLP gRPC endpoint for span export.
    """
    global _observability_initialized
    if _observability_initialized:
        return

    from .tracing import init_tracing
    init_tracing(service_name=service_name, otlp_endpoint=otlp_endpoint)

    default_storage_logger.info(
        "Observability initialized",
        extra={"service_name": service_name, "otlp_endpoint": otlp_endpoint},
    )

    _observability_initialized = True


# ═══════════════════════════════════════════════════════════════════════════
# Timing / profiling context managers
# ═══════════════════════════════════════════════════════════════════════════

@contextmanager
def pipeline_stage_timer(
    stage: str,
    video_id: str = "",
    extra_attributes: dict[str, str] | None = None,
) -> Generator[dict[str, Any], None, None]:
    """
    Context manager that records pipeline stage duration, success/failure,
    and OpenTelemetry span.

    Records:
      - horizon_pipeline_stage_duration_seconds histogram
      - horizon_pipeline_stage_success_total / failure_total counters
      - OpenTelemetry trace span (if available)
      - Structured log on completion

    Usage:
        with pipeline_stage_timer("rendering", video_id="abc") as ctx:
            do_work()
            ctx["success"] = True
    """
    info: dict[str, Any] = {
        "success": False,
        "error": None,
        "error_type": None,
    }
    start = time.monotonic()
    attrs = dict(extra_attributes or {})
    attrs["stage"] = stage
    if video_id:
        attrs["video_id"] = video_id

    tracer = get_tracer()
    span = tracer.start_as_current_span(f"pipeline.{stage}", attributes=attrs)
    span_ctx = span.__enter__()

    try:
        yield info
    except Exception as exc:
        info["success"] = False
        info["error"] = str(exc)
        info["error_type"] = type(exc).__name__
        raise
    finally:
        elapsed = time.monotonic() - start
        success_str = str(info.get("success", False)).lower()

        # Record metrics
        pipeline_stage_duration_seconds.labels(
            stage=stage,
            video_id=video_id or "unknown",
            success=success_str,
        ).observe(elapsed)

        if info.get("success"):
            pipeline_stage_success_total.labels(stage=stage).inc()
        else:
            pipeline_stage_failure_total.labels(
                stage=stage,
                error_type=info.get("error_type", "unknown"),
            ).inc()

        # Set span attributes
        if hasattr(span_ctx, "set_attribute"):
            span_ctx.set_attribute("success", success_str)
            span_ctx.set_attribute("duration_seconds", elapsed)
            if info.get("error"):
                span_ctx.set_attribute("error", info["error"])
            span_ctx.set_status(
                _otel_status_ok() if info.get("success") else _otel_status_error(info.get("error", ""))
            )

        # Log completion
        default_storage_logger.info(
            f"Pipeline stage {stage} {'succeeded' if info.get('success') else 'failed'}",
            extra={
                "stage": stage,
                "video_id": video_id or "unknown",
                "success": info.get("success", False),
                "duration_seconds": round(elapsed, 3),
                "duration_ms": round(elapsed * 1000, 1),
                "error": info.get("error"),
            },
        )

        span_ctx.__exit__(None, None, None)


def _otel_status_ok() -> Any:
    """Return OpenTelemetry OK status."""
    try:
        from opentelemetry.trace import Status, StatusCode
        return Status(StatusCode.OK)
    except ImportError:
        return None


def _otel_status_error(description: str) -> Any:
    """Return OpenTelemetry error status."""
    try:
        from opentelemetry.trace import Status, StatusCode
        return Status(StatusCode.ERROR, description=description)
    except ImportError:
        return None


@contextmanager
def render_timer(
    profile: str,
    clip_id: str = "",
) -> Generator[dict[str, Any], None, None]:
    """
    Context manager for clip render timing.

    Records render_duration_seconds, render_output_bytes,
    render_success_total, render_failure_total.

    Usage:
        with render_timer(profile="tiktok") as ctx:
            output = render()
            ctx["output_size"] = output.size
            ctx["success"] = True
    """
    info: dict[str, Any] = {"success": False, "output_size": 0, "error": None, "error_type": None}
    start = time.monotonic()
    try:
        yield info
    except Exception as exc:
        info["error"] = str(exc)
        info["error_type"] = type(exc).__name__
        raise
    finally:
        elapsed = time.monotonic() - start
        success_str = str(info.get("success", False)).lower()

        render_duration_seconds.labels(profile=profile, success=success_str).observe(elapsed)

        output_size = info.get("output_size", 0)
        if output_size > 0:
            render_output_bytes.labels(profile=profile).observe(output_size)

        if info.get("success"):
            render_success_total.labels(profile=profile).inc()
        else:
            render_failure_total.labels(
                profile=profile,
                error_type=info.get("error_type", "unknown"),
            ).inc()

        default_storage_logger.info(
            f"Render {'succeeded' if info.get('success') else 'failed'} [{profile}]",
            extra={
                "profile": profile,
                "clip_id": clip_id or "unknown",
                "success": info.get("success", False),
                "duration_seconds": round(elapsed, 3),
                "output_size_bytes": output_size,
                "error": info.get("error"),
            },
        )


@contextmanager
def export_timer(profile: str) -> Generator[dict[str, Any], None, None]:
    """
    Context manager for export stage timing.

    Records export_duration_seconds, export_output_bytes,
    export_success_total, export_failure_total.
    """
    info: dict[str, Any] = {"success": False, "output_size": 0, "error": None, "error_type": None}
    start = time.monotonic()
    try:
        yield info
    except Exception as exc:
        info["error"] = str(exc)
        info["error_type"] = type(exc).__name__
        raise
    finally:
        elapsed = time.monotonic() - start
        success_str = str(info.get("success", False)).lower()

        export_duration_seconds.labels(profile=profile, success=success_str).observe(elapsed)

        output_size = info.get("output_size", 0)
        if output_size > 0:
            export_output_bytes.labels(profile=profile).observe(output_size)

        if info.get("success"):
            export_success_total.labels(profile=profile).inc()
        else:
            export_failure_total.labels(
                profile=profile,
                error_type=info.get("error_type", "unknown"),
            ).inc()

        default_storage_logger.info(
            f"Export {'succeeded' if info.get('success') else 'failed'} [{profile}]",
            extra={
                "profile": profile,
                "success": info.get("success", False),
                "duration_seconds": round(elapsed, 3),
                "output_size_bytes": output_size,
                "error": info.get("error"),
            },
        )


# ═══════════════════════════════════════════════════════════════════════════
# Task instrumentation helpers
# ═══════════════════════════════════════════════════════════════════════════

@contextmanager
def track_task(
    task_name: str,
    stage: str = "",
) -> Generator[dict[str, Any], None, None]:
    """
    Context manager for Celery task instrumentation.

    Records task_duration_seconds, task_running gauge,
    and provides structured logging.

    Usage:
        with track_task("render_clips", stage="rendering") as ctx:
            result = execute()
            ctx["success"] = True
    """
    info: dict[str, Any] = {
        "success": False,
        "error": None,
        "error_type": None,
        "duration_ms": 0.0,
    }
    task_running.labels(task_name=task_name, stage=stage or task_name).inc()
    start = time.monotonic()
    try:
        yield info
    except Exception as exc:
        info["error"] = str(exc)
        info["error_type"] = type(exc).__name__
        raise
    finally:
        elapsed = time.monotonic() - start
        info["duration_ms"] = elapsed * 1000
        task_running.labels(task_name=task_name, stage=stage or task_name).dec()
        success_str = str(info.get("success", False)).lower()

        task_duration_seconds.labels(
            task_name=task_name,
            stage=stage or task_name,
            success=success_str,
        ).observe(elapsed)

        if info.get("error_type"):
            task_retries_total.labels(
                task_name=task_name,
                stage=stage or task_name,
            ).inc()
