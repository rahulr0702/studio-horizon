"""
orchestration/__init__.py

Distributed task orchestration for STUDIO-Horizon.

This module provides:
  - Celery application factory
  - Pipeline task definitions (acquisition, normalization, transcription, clip detection)
  - Queue isolation and routing
  - Telemetry and metrics collection
  - Failure recovery and idempotency utilities

Architecture:
  Each pipeline stage runs as an independent Celery task.
  Tasks communicate via persistent artifacts (files) and database state.
  No in-memory coupling between stages.
  Dedicated queues per stage enable isolated worker pools (including future GPU workers).
"""

from __future__ import annotations

from .celery_app import create_celery_app, default_celery_app

__all__ = [
    "create_celery_app",
    "default_celery_app",
]
