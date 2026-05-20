"""
infrastructure/observability/tracing.py

OpenTelemetry tracing integration for the STUDIO-Horizon platform.

Provides:
  - Tracer provider initialization (conditional on OTEL package presence)
  - Span context propagation across Celery task boundaries
  - Convenience context managers for pipeline stage tracing
  - Dictionary-based context carriers for serialization

All instrumentation is optional — the system works without
opentelemetry packages installed.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any, Callable, Generator

_OTEL_AVAILABLE: bool = False

try:
    from opentelemetry import context as _otel_context
    from opentelemetry import trace as _otel_trace
    from opentelemetry.propagate import extract as _otel_extract
    from opentelemetry.propagate import inject as _otel_inject
    from opentelemetry.sdk.trace import TracerProvider as _TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor as _BatchSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    _OTEL_AVAILABLE = True
except ImportError:
    _otel_trace = None
    _otel_context = None
    _otel_extract = None
    _otel_inject = None
    _TracerProvider = None
    _BatchSpanProcessor = None
    InMemorySpanExporter = None


# ── Singleton tracer ─────────────────────────────────────────────────────────

_tracer_lock = threading.Lock()
_tracer_instance: Any = None


def get_tracer(service_name: str = "studio-horizon") -> Any:
    """
    Return the application tracer instance.

    Returns a no-op tracer when OpenTelemetry is not installed.
    """
    global _tracer_instance
    if _tracer_instance is not None:
        return _tracer_instance

    if not _OTEL_AVAILABLE or _otel_trace is None:
        _tracer_instance = _NoopTracer()
        return _tracer_instance

    with _tracer_lock:
        if _tracer_instance is not None:
            return _tracer_instance
        provider = _TracerProvider()
        _otel_trace.set_tracer_provider(provider)
        _tracer_instance = _otel_trace.get_tracer(service_name)
    return _tracer_instance


def init_tracing(
    service_name: str = "studio-horizon",
    otlp_endpoint: str | None = None,
) -> Any:
    """
    Initialize tracing with an optional OTLP exporter.

    Args:
        service_name: Service name for trace identification.
        otlp_endpoint: OTLP gRPC endpoint (e.g. "http://localhost:4317").

    Returns:
        The application tracer instance (no-op if OTEL not installed).
    """
    if not _OTEL_AVAILABLE or _TracerProvider is None:
        return get_tracer(service_name)

    provider = _TracerProvider()

    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            span_processor = _BatchSpanProcessor(
                OTLPSpanExporter(endpoint=otlp_endpoint)
            )
            provider.add_span_processor(span_processor)
        except ImportError:
            pass

    if _otel_trace is not None:
        _otel_trace.set_tracer_provider(provider)

    global _tracer_instance
    _tracer_instance = _otel_trace.get_tracer(service_name) if _otel_trace is not None else _NoopTracer()
    return _tracer_instance


# ── Context propagation helpers ──────────────────────────────────────────────


def extract_trace_context(carrier: dict[str, str]) -> object:
    """
    Extract trace context from a dictionary carrier.

    Used to propagate trace context across Celery task boundaries.
    Returns the extracted context (no-op context if OTEL not installed).
    """
    if _OTEL_AVAILABLE and _otel_extract is not None:
        return _otel_extract(carrier)
    return _NoopSpanContext()


def inject_trace_context(carrier: dict[str, str]) -> dict[str, str]:
    """
    Inject current trace context into a dictionary carrier.

    Used to propagate trace context when dispatching Celery tasks.
    """
    if _OTEL_AVAILABLE and _otel_inject is not None:
        _otel_inject(carrier)
    return carrier


# ── No-op types for when OTEL is not installed ──────────────────────────────


class _NoopSpan:
    """No-op span that satisfies the OpenTelemetry span interface."""

    def __enter__(self) -> _NoopSpan:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_status(self, status: Any) -> None:
        pass

    def add_event(self, name: str, attributes: dict | None = None) -> None:
        pass

    def end(self) -> None:
        pass

    def get_span_context(self) -> Any:
        return None


class _NoopSpanContext:
    """No-op context for trace propagation."""

    def __enter__(self) -> _NoopSpanContext:
        return self

    def __exit__(self, *args: Any) -> None:
        pass


class _NoopTracer:
    """No-op tracer that returns no-op spans."""

    def start_span(self, name: str, context: Any = None, attributes: dict | None = None) -> _NoopSpan:
        return _NoopSpan()

    def start_as_current_span(self, name: str, context: Any = None, attributes: dict | None = None) -> _NoopSpan:
        return _NoopSpan()

    def use_span(self, span: Any) -> _NoopSpan:
        return _NoopSpan()


# ── Convenience context managers ─────────────────────────────────────────────


@contextmanager
def trace_stage(
    stage_name: str,
    attributes: dict[str, str] | None = None,
    tracer: Any = None,
) -> Generator[Any, None, None]:
    """
    Context manager that creates a tracing span for a pipeline stage.

    Usage:
        with trace_stage("rendering", {"video_id": "abc123"}):
            render_clip()
    """
    if tracer is None:
        tracer = get_tracer()
    attrs = dict(attributes or {})
    with tracer.start_as_current_span(stage_name, attributes=attrs) as span:
        yield span


def trace_celery_task(headers: dict[str, str] | None = None) -> Callable:
    """
    Decorator that wraps a Celery task function with tracing.

    Extracts trace context from task headers and creates a child span.

    Usage:
        @shared_task(...)
        @trace_celery_task()
        def my_task(self, ...):
            ...

    Note: This is a convenience decorator. For production, use the
    Celery signal-based instrumentation in orchestration/instrumentation.py.
    """
    def decorator(task_fn: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            carrier = headers or {}
            ctx = extract_trace_context(carrier)
            tracer = get_tracer()
            with tracer.start_as_current_span(
                task_fn.__name__,
                context=ctx,
            ) as span:
                return task_fn(*args, **kwargs)
        return wrapper
    return decorator
