"""
api/routers/metrics.py

Prometheus metrics exposition endpoint for the STUDIO-Horizon API.

Exposes:
  GET /api/v1/metrics — Prometheus text-format metrics

No authentication required (metrics are read-only system data).
"""

from __future__ import annotations

from fastapi import APIRouter, Response
from fastapi.responses import PlainTextResponse

from infrastructure.observability.metrics_registry import generate_latest

from ..versioning import v1_router

metrics_router = v1_router(tags=["Metrics"])


@metrics_router.get(
    "/metrics",
    summary="Prometheus metrics in exposition format",
    responses={
        200: {
            "description": "Prometheus text-format metrics",
            "content": {"text/plain": {}},
        },
        503: {
            "description": "Metrics unavailable (prometheus_client not installed)",
        },
    },
)
async def metrics_endpoint() -> Response:
    """Return Prometheus-compatible metrics in text exposition format."""
    data = generate_latest()
    if data is None:
        return PlainTextResponse(
            content="# Metrics unavailable: prometheus_client not installed\n",
            status_code=503,
            media_type="text/plain",
        )
    return PlainTextResponse(
        content=data.decode("utf-8"),
        media_type="text/plain",
    )
