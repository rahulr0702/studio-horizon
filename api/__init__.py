"""
api/__init__.py

FastAPI service layer for STUDIO-Horizon.

This module provides:
  - Versioned REST API (v1)
  - Modular routers (health, jobs, clips, artifacts)
  - Dependency injection for infrastructure components
  - Middleware (request ID, timing, error handling, CORS)
  - Business logic services
  - Lifecycle hooks (startup, shutdown)

Architecture:
  - FastAPI application factory (create_app) for testability
  - Pydantic v2 schemas for request/response validation
  - Dependency injection via FastAPI's Depends()
  - All endpoints are async (I/O-bound operations use asyncio.to_thread)
  - Celery tasks are dispatched, not awaited in request handlers
"""

from __future__ import annotations

from .app import create_app

__all__ = [
    "create_app",
]
