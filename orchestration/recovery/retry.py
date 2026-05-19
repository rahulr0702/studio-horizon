"""
orchestration/recovery/retry.py

Retry policy and state management for Celery tasks.

Provides:
  - Exponential backoff calculation
  - Retry policy dataclass (max_retries, backoff, jitter)
  - should_retry decision helper
  - RetryState tracker for observability

Design:
  Retry policies are per-task-stage. The default policy uses
  exponential backoff with jitter. Transient errors (network,
  timeout) trigger retries. Permanent errors (invalid input,
  corrupted file) do not.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetryPolicy:
    """
    Retry policy for a pipeline task.

    Attributes:
        max_retries: Maximum number of retry attempts.
        base_delay_seconds: Initial delay before first retry.
        backoff_factor: Multiplier for each subsequent retry delay.
        max_delay_seconds: Maximum delay cap (prevents infinite wait).
        jitter: If True, add random jitter to delay (±50%).
        retryable_exceptions: Tuple of exception types that trigger retry.
                              If None, all exceptions are retryable.
    """

    max_retries: int = 3
    base_delay_seconds: float = 10.0
    backoff_factor: float = 2.0
    max_delay_seconds: float = 600.0  # 10 minutes
    jitter: bool = True
    retryable_exceptions: tuple[type[Exception], ...] | None = None


@dataclass
class RetryState:
    """
    Current retry state for a task execution.

    Tracked across retries for observability and decision-making.
    """

    task_name: str
    video_id: str
    attempt: int = 0
    max_retries: int = 3
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_exhausted(self) -> bool:
        return self.attempt >= self.max_retries

    @property
    def last_error(self) -> str | None:
        if not self.errors:
            return None
        return self.errors[-1].get("message")

    def record_attempt(self, error: str | None = None) -> None:
        self.attempt += 1
        if error:
            self.errors.append({
                "attempt": self.attempt,
                "message": error,
                "timestamp": time.time(),
            })


def exponential_backoff(policy: RetryPolicy, attempt: int) -> float:
    """
    Calculate delay before next retry using exponential backoff.

    Args:
        policy: RetryPolicy with backoff configuration.
        attempt: Current attempt number (1-indexed).

    Returns:
        Delay in seconds before next retry.
    """
    delay = min(
        policy.base_delay_seconds * (policy.backoff_factor ** (attempt - 1)),
        policy.max_delay_seconds,
    )

    if policy.jitter:
        jitter_range = delay * 0.5
        delay += random.uniform(-jitter_range, jitter_range)
        delay = max(0.5, delay)  # Minimum 500ms

    return delay


def should_retry(
    exception: Exception,
    policy: RetryPolicy,
    state: RetryState,
) -> bool:
    """
    Determine whether a task should be retried.

    Args:
        exception: The exception that occurred.
        policy: Retry policy configuration.
        state: Current retry state.

    Returns:
        True if the task should be retried, False otherwise.
    """
    if state.is_exhausted:
        return False

    if policy.retryable_exceptions is not None:
        if not isinstance(exception, policy.retryable_exceptions):
            return False

    return True


# Default retry policy (used by HorizonTask base class)
default_retry_policy = RetryPolicy()
