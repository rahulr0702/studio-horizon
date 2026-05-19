"""
api/middleware/request_id.py

Request ID middleware.

Injects a unique X-Request-ID header into every request and response.
Enables distributed tracing across services and log correlation.

The request ID is:
  - Taken from incoming X-Request-ID header if present (propagation)
  - Generated as UUID4 if not present
  - Added to request.state.request_id for downstream access
  - Added to response headers for client-side tracing
"""

from __future__ import annotations

import uuid
from typing import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Middleware that ensures every request has a unique X-Request-ID.

    Usage (added automatically in create_app):
        app.add_middleware(RequestIDMiddleware)
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        return response
