"""
api/middleware/timing.py

Request timing middleware with Prometheus metrics recording.

Records:
  - X-Duration-MS response header (milliseconds)
  - horizon_http_request_duration_seconds histogram
  - horizon_http_requests_total counter
  - horizon_http_errors_total counter (4xx/5xx)
  - Structured log for slow requests (>5s)
"""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from infrastructure.observability.metrics_registry import (
    http_request_duration_seconds,
    http_requests_total,
    http_errors_total,
)
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


class TimingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that records request duration, metrics, and slow-request logs.
    """

    def __init__(self, app: ASGIApp, slow_request_ms: float = 5000.0) -> None:
        super().__init__(app)
        self.slow_request_ms = slow_request_ms

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.monotonic()
        method = request.method
        path = str(request.url.path)

        try:
            response = await call_next(request)
        except Exception as exc:
            duration_ms = (time.monotonic() - start) * 1000
            elapsed = duration_ms / 1000

            http_request_duration_seconds.labels(
                method=method, path=path, status_code="500",
            ).observe(elapsed)
            http_requests_total.labels(
                method=method, path=path, status_code="500",
            ).inc()
            http_errors_total.labels(
                method=method, path=path, status_code="500",
            ).inc()

            raise

        duration_ms = (time.monotonic() - start) * 1000
        elapsed = duration_ms / 1000
        status_code = str(response.status_code)

        # Record Prometheus metrics
        http_request_duration_seconds.labels(
            method=method, path=path, status_code=status_code,
        ).observe(elapsed)
        http_requests_total.labels(
            method=method, path=path, status_code=status_code,
        ).inc()

        # Record error metrics for 4xx/5xx
        if response.status_code >= 400:
            http_errors_total.labels(
                method=method, path=path, status_code=status_code,
            ).inc()

        # Add duration header
        response.headers["X-Duration-MS"] = str(round(duration_ms, 1))

        # Log slow requests
        if duration_ms > self.slow_request_ms:
            request_id = getattr(request.state, "request_id", "unknown")
            default_storage_logger.warning(
                "Slow API request",
                extra={
                    "request_id": request_id,
                    "method": method,
                    "path": path,
                    "duration_ms": round(duration_ms, 1),
                    "status_code": response.status_code,
                },
            )

        return response
