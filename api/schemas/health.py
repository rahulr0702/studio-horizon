"""
api/schemas/health.py

Health check response schemas.

Provides structured responses for:
  - /health       — overall system health
  - /health/ready — readiness probe (Kubernetes)
  - /health/live  — liveness probe (Kubernetes)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class HealthStatus(BaseModel):
    """A single component health status."""

    status: str = Field(
        ..., description="Component status: ok, degraded, or down"
    )
    detail: str | None = Field(None, description="Optional detail message")
    duration_ms: float | None = Field(None, description="Check duration")


class HealthResponse(BaseModel):
    """Overall system health response."""

    status: str = Field(..., description="Overall status: healthy, degraded, or unhealthy")
    version: str = Field("1.0.0", description="API version")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    components: dict[str, HealthStatus] = Field(
        default_factory=dict, description="Per-component health"
    )


class ReadinessResponse(BaseModel):
    """Kubernetes readiness probe."""

    ready: bool = Field(..., description="True if the service can accept traffic")
    checks: dict[str, bool] = Field(
        default_factory=dict, description="Per-component ready checks"
    )


class LivenessResponse(BaseModel):
    """Kubernetes liveness probe."""

    alive: bool = Field(True, description="True if the service is running")
