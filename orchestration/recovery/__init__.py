"""
orchestration/recovery/__init__.py

Failure recovery and idempotency utilities for pipeline tasks.

Provides:
  - Retry policies with exponential backoff
  - Idempotency key management (prevent duplicate execution)
  - Artifact reuse after retry (avoid re-downloading/re-transcribing)
  - Partial pipeline recovery (resume from failed stage)

Design:
  Each task checks for existing artifacts before starting work.
  If artifacts exist from a previous (failed) run, they are reused.
  This avoids re-running expensive stages unnecessarily.
"""

from __future__ import annotations

from .retry import (
    RetryPolicy,
    RetryState,
    exponential_backoff,
    default_retry_policy,
    should_retry,
)
from .idempotency import (
    IdempotencyChecker,
    default_idempotency_checker,
    is_already_processed,
    mark_processed,
)
from .artifact_reuse import (
    ArtifactReuseManager,
    default_artifact_reuse,
    find_existing_artifacts,
    reuse_or_create,
)

__all__ = [
    "RetryPolicy",
    "RetryState",
    "exponential_backoff",
    "default_retry_policy",
    "should_retry",
    "IdempotencyChecker",
    "default_idempotency_checker",
    "is_already_processed",
    "mark_processed",
    "ArtifactReuseManager",
    "default_artifact_reuse",
    "find_existing_artifacts",
    "reuse_or_create",
]
