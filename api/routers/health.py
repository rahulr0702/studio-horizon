"""
api/routers/health.py

Health check endpoints for Kubernetes and monitoring.

Endpoints:
  GET /api/v1/health       — Full health report (all components)
  GET /api/v1/health/ready — Readiness probe (can we serve traffic?)
  GET /api/v1/health/live  — Liveness probe (is the process alive?)
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from api.dependencies.config import get_config
from api.schemas.health import (
    HealthResponse,
    HealthStatus,
    LivenessResponse,
    ReadinessResponse,
)
from infrastructure.config import InfrastructureConfig
from infrastructure.database.repository import default_repository

from ..versioning import v1_router

health_router = v1_router(tags=["Health"])


@health_router.get(
    "/health",
    response_model=HealthResponse,
    summary="Full system health check",
)
async def health_check(
    cfg: InfrastructureConfig = Depends(get_config),
) -> HealthResponse:
    """Return comprehensive health status for all system components."""
    components: dict[str, HealthStatus] = {}

    # Database check
    db_start = time.monotonic()
    try:
        db_ok = default_repository.check_connection()
        db_duration = (time.monotonic() - db_start) * 1000
        components["database"] = HealthStatus(
            status="ok" if db_ok else "down",
            detail="Connection successful" if db_ok else "Connection failed",
            duration_ms=round(db_duration, 1),
        )
    except Exception as exc:
        components["database"] = HealthStatus(
            status="down",
            detail=str(exc),
        )

    # Storage check
    storage_start = time.monotonic()
    try:
        base = cfg.STORAGE_BASE
        base.mkdir(parents=True, exist_ok=True)
        storage_duration = (time.monotonic() - storage_start) * 1000
        components["storage"] = HealthStatus(
            status="ok",
            detail=f"Storage base: {base}",
            duration_ms=round(storage_duration, 1),
        )
    except Exception as exc:
        components["storage"] = HealthStatus(
            status="down",
            detail=str(exc),
        )

    overall = "healthy"
    for comp in components.values():
        if comp.status == "down":
            overall = "unhealthy"
            break
        if comp.status == "degraded":
            overall = "degraded"

    return HealthResponse(
        status=overall,
        components=components,
    )


@health_router.get(
    "/health/ready",
    response_model=ReadinessResponse,
    summary="Kubernetes readiness probe",
)
async def readiness_check() -> ReadinessResponse:
    """Check if the service is ready to accept traffic."""
    checks: dict[str, bool] = {
        "database": False,
    }

    try:
        checks["database"] = default_repository.check_connection()
    except Exception:
        checks["database"] = False

    all_ready = all(checks.values())

    return ReadinessResponse(
        ready=all_ready,
        checks=checks,
    )


@health_router.get(
    "/health/live",
    response_model=LivenessResponse,
    summary="Kubernetes liveness probe",
)
async def liveness_check() -> LivenessResponse:
    """Check if the service process is alive."""
    return LivenessResponse(alive=True)
