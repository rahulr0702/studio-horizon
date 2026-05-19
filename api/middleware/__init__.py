"""
api/middleware/__init__.py

FastAPI middleware for STUDIO-Horizon.

Provides:
  - RequestIDMiddleware: injects X-Request-ID header for tracing
  - TimingMiddleware: records per-request execution duration
  - Error handlers: structured JSON error responses
"""

from __future__ import annotations

from .request_id import RequestIDMiddleware
from .timing import TimingMiddleware
from .error_handler import add_error_handlers

__all__ = [
    "RequestIDMiddleware",
    "TimingMiddleware",
    "add_error_handlers",
]
