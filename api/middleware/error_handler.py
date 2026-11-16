"""
api/middleware/error_handler.py

Global error handlers for the FastAPI application.

Provides structured JSON error responses for:
  - ValidationError (422)
  - HTTPException (4xx/5xx)
  - Unhandled exceptions (500)
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from infrastructure.observability.storage_logger import (
    default_storage_logger,
)


def add_error_handlers(app: FastAPI) -> None:
    """Register global error handlers on the FastAPI application."""

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
        errors = exc.errors()

        default_storage_logger.warning(
            "Request validation error",
            extra={
                "request_id": request_id,
                "path": str(request.url.path),
                "errors": errors,
            },
        )

        return JSONResponse(
            status_code=422,
            content=_error_response(
                code="validation_error",
                message="Request validation failed",
                details=_format_validation_errors(errors),
                request_id=request_id,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        return JSONResponse(
            status_code=exc.status_code,
            content=_error_response(
                code="http_error",
                message=str(exc.detail),
                request_id=request_id,
            ),
            # Preserve Retry-After, WWW-Authenticate etc. set by the route.
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

        default_storage_logger.error(
            "Unhandled API error",
            extra={
                "request_id": request_id,
                "path": str(request.url.path),
                "error": str(exc),
                "error_type": type(exc).__name__,
            },
            exc_info=True,
        )

        return JSONResponse(
            status_code=500,
            content=_error_response(
                code="internal_error",
                message="An unexpected error occurred",
                request_id=request_id,
            ),
        )


def _error_response(
    code: str,
    message: str,
    details: Any = None,
    request_id: str = "",
) -> dict[str, Any]:
    error: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if details:
        error["details"] = details
    return {"error": error, "request_id": request_id}


def _format_validation_errors(errors: list[dict]) -> list[dict]:
    formatted = []
    for err in errors:
        formatted.append({
            "field": " -> ".join(str(loc) for loc in err.get("loc", [])),
            "message": err.get("msg", ""),
            "type": err.get("type", ""),
        })
    return formatted
