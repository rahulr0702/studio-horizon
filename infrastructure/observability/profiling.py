"""
infrastructure/observability/profiling.py

Performance profiling infrastructure for the STUDIO-Horizon platform.

Provides timing context managers and decorators for fine-grained
performance instrumentation of critical operations:

  - FFmpeg execution
  - Transcription (faster-whisper)
  - Clip scoring/ranking
  - Subtitle composition
  - Filter graph building
  - I/O operations

All profilers record:
  - Duration to Prometheus histograms (when available)
  - Structured log entries
  - OpenTelemetry spans (when available)

Usage:
    from infrastructure.observability.profiling import profile_operation

    with profile_operation("ffmpeg_render", {"profile": "tiktok"}) as ctx:
        result = run_ffmpeg(...)
        ctx["output_size"] = result.size
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Generator

from infrastructure.observability.storage_logger import default_storage_logger
from infrastructure.observability.tracing import get_tracer


# ── Fine-grained operation profiler ──────────────────────────────────────────

@contextmanager
def profile_operation(
    operation_name: str,
    attributes: dict[str, str] | None = None,
    log_on_exit: bool = True,
) -> Generator[dict[str, Any], None, None]:
    """
    Profile a named operation with timing, logging, and tracing.

    Records:
      - Duration via structured log
      - OpenTelemetry span (if available)
      - Custom attributes (e.g. operation size, item count)

    Usage:
        with profile_operation("transcribe_segment",
                               {"language": "en", "segment_count": "42"}) as ctx:
            result = transcribe(audio)
            ctx["duration_ms"] = result.duration
    """
    info: dict[str, Any] = {
        "success": False,
        "duration_ms": 0.0,
        "error": None,
        "items_processed": 0,
        "output_size": 0,
    }
    start = time.monotonic()
    attrs = dict(attributes or {})
    attrs["operation"] = operation_name

    tracer = get_tracer()
    span = tracer.start_as_current_span(f"op.{operation_name}", attributes=attrs)
    span_ctx = span.__enter__()

    try:
        yield info
        info["success"] = True
    except Exception as exc:
        info["error"] = str(exc)
        info["success"] = False
        if hasattr(span_ctx, "set_attribute"):
            span_ctx.set_attribute("error", str(exc))
        raise
    finally:
        elapsed = time.monotonic() - start
        info["duration_ms"] = elapsed * 1000

        if hasattr(span_ctx, "set_attribute"):
            span_ctx.set_attribute("duration_seconds", elapsed)
            span_ctx.set_attribute("items_processed", str(info.get("items_processed", 0)))

        span_ctx.__exit__(None, None, None)

        if log_on_exit:
            default_storage_logger.info(
                f"Operation {operation_name} "
                f"{'completed' if info.get('success') else 'failed'} "
                f"in {info['duration_ms']:.1f}ms",
                extra={
                    "operation": operation_name,
                    "duration_ms": round(info["duration_ms"], 1),
                    "duration_seconds": round(elapsed, 3),
                    "success": info.get("success", False),
                    "items_processed": info.get("items_processed", 0),
                    "output_size": info.get("output_size", 0),
                    "error": info.get("error"),
                    **(attributes or {}),
                },
            )


# ── Convenience profilers for common operations ──────────────────────────────

@contextmanager
def profile_ffmpeg(
    filter_complex: str = "",
    encoder: str = "",
) -> Generator[dict[str, Any], None, None]:
    """
    Profile an FFmpeg subprocess execution.

    Usage:
        with profile_ffmpeg(encoder="h264_nvenc") as ctx:
            result = subprocess.run(cmd)
            ctx["success"] = result.returncode == 0
            ctx["output_size"] = Path(output).stat().st_size
    """
    attrs = {"filter_complex": filter_complex[:100], "encoder": encoder}
    with profile_operation("ffmpeg_execution", attributes=attrs) as ctx:
        yield ctx


@contextmanager
def profile_transcription(
    language: str = "",
    model_size: str = "",
) -> Generator[dict[str, Any], None, None]:
    """
    Profile a transcription engine execution.

    Usage:
        with profile_transcription(language="en", model_size="large-v3") as ctx:
            result = transcribe(audio)
            ctx["success"] = result.success
            ctx["items_processed"] = len(result.segments)
    """
    attrs = {"language": language, "model_size": model_size}
    with profile_operation("transcription", attributes=attrs) as ctx:
        yield ctx


@contextmanager
def profile_clip_scoring(
    clip_count: int = 0,
) -> Generator[dict[str, Any], None, None]:
    """
    Profile clip detection scoring/ranking.

    Usage:
        with profile_clip_scoring(clip_count=50) as ctx:
            clips = ranker.score(segments)
            ctx["success"] = True
            ctx["items_processed"] = len(clips)
    """
    attrs = {"clip_count": str(clip_count)}
    with profile_operation("clip_scoring", attributes=attrs) as ctx:
        ctx["items_processed"] = clip_count
        yield ctx


@contextmanager
def profile_subtitle_composition(
    segment_count: int = 0,
) -> Generator[dict[str, Any], None, None]:
    """
    Profile ASS subtitle document composition.

    Usage:
        with profile_subtitle_composition(segment_count=120) as ctx:
            doc = composer.build(segments)
            ctx["success"] = True
            ctx["items_processed"] = len(segments)
    """
    attrs = {"segment_count": str(segment_count)}
    with profile_operation("subtitle_composition", attributes=attrs) as ctx:
        ctx["items_processed"] = segment_count
        yield ctx


@contextmanager
def profile_filter_graph(
    node_count: int = 0,
) -> Generator[dict[str, Any], None, None]:
    """
    Profile FFmpeg filter graph construction.

    Usage:
        with profile_filter_graph(node_count=4) as ctx:
            graph = FilterGraph.vertical_clip_pipeline(...)
            ctx["success"] = True
    """
    attrs = {"node_count": str(node_count)}
    with profile_operation("filter_graph_build", attributes=attrs) as ctx:
        yield ctx


@contextmanager
def profile_io(
    operation: str = "read",
    file_size_bytes: int = 0,
) -> Generator[dict[str, Any], None, None]:
    """
    Profile file I/O operations (read/write/copy).

    Usage:
        with profile_io(operation="copy", file_size_bytes=1048576) as ctx:
            shutil.copy2(src, dst)
            ctx["success"] = True
    """
    attrs = {"io_operation": operation, "file_size_bytes": str(file_size_bytes)}
    with profile_operation(f"io_{operation}", attributes=attrs) as ctx:
        yield ctx
