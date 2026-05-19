"""
orchestration/telemetry/instrumentation.py

Task instrumentation utilities for Celery tasks.

Provides:
  - instrument_task: decorator that records metrics for any function
  - task_timed: context manager for timing code blocks

These are used by the HorizonTask base class and can also be applied
to non-Celery functions for consistent observability.
"""

from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from typing import Any, Callable, Generator

from .metrics import default_task_metrics


def instrument_task(task_name: str) -> Callable:
    """
    Decorator: instrument a function with timing and success/failure metrics.

    Usage:
        @instrument_task("my_task")
        def my_func(video_id: str) -> dict:
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.monotonic()
            try:
                result = func(*args, **kwargs)
                duration_ms = (time.monotonic() - start) * 1000
                success = not (isinstance(result, dict) and result.get("error"))
                default_task_metrics.record_run(
                    task_name, success=success, duration_ms=duration_ms
                )
                return result
            except Exception:
                duration_ms = (time.monotonic() - start) * 1000
                default_task_metrics.record_run(
                    task_name, success=False, duration_ms=duration_ms
                )
                raise

        return wrapper

    return decorator


@contextmanager
def task_timed(task_name: str) -> Generator[dict[str, float], None, None]:
    """
    Context manager: time a code block and record metrics.

    Usage:
        with task_timed("transcription") as timing:
            result = run_transcription()
        print(f"Took {timing['duration_ms']}ms")
    """
    start = time.monotonic()
    timing: dict[str, float] = {}
    try:
        yield timing
    except Exception:
        duration_ms = (time.monotonic() - start) * 1000
        default_task_metrics.record_run(
            task_name, success=False, duration_ms=duration_ms
        )
        timing["duration_ms"] = duration_ms
        raise
    else:
        duration_ms = (time.monotonic() - start) * 1000
        default_task_metrics.record_run(
            task_name, success=True, duration_ms=duration_ms
        )
        timing["duration_ms"] = duration_ms
