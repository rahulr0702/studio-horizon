"""
orchestration/tasks/__init__.py

Pipeline task definitions for STUDIO-Horizon.

Each module defines one or more Celery tasks for a pipeline stage.
Tasks are designed to be:
  - Idempotent (safe to retry)
  - Self-contained (no in-memory coupling to other tasks)
  - Deterministic (same input → same artifacts)
  - Observability-instrumented

Task naming convention:
  orchestration.tasks.{stage}.{operation}
"""

from __future__ import annotations
