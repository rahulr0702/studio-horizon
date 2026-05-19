"""
api/middleware/timing.py

Request timing middleware.

Records the execution duration of every HTTP request and adds
X-Duration-MS header to the response.
"""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


class TimingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that records request duration.

    Adds X-Duration-MS response header (in milliseconds).
    Logs requests that exceed the slow threshold.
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
        response = await call_next(request)
        duration_ms = (time.monotonic() - start) * 1000

        response.headers["X-Duration-MS"] = str(round(duration_ms, 1))

        if duration_ms > self.slow_request_ms:
            request_id = getattr(request.state, "request_id", "unknown")
            default_storage_logger.warning(
                "Slow API request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": str(request.url.path),
                    "duration_ms": round(duration_ms, 1),
                    "status_code": response.status_code,
                },
            )

        return response
