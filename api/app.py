"""
api/app.py

FastAPI application factory for STUDIO-Horizon.

Creates and configures a FastAPI instance with:
  - Versioned API routers
  - CORS middleware
  - Request ID middleware
  - Timing middleware
  - Global error handlers
  - Startup/shutdown lifecycle hooks
  - Dependency injection container
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.models import create_db_engine, init_db

from .lifecycle.startup import on_startup
from .lifecycle.shutdown import on_shutdown
from .middleware.error_handler import add_error_handlers
from .middleware.request_id import RequestIDMiddleware
from .middleware.timing import TimingMiddleware
from .routers.health import health_router
from .routers.jobs import jobs_router
from .routers.clips import clips_router
from .routers.artifacts import artifacts_router
from .routers.metrics import metrics_router


def create_app(
    title: str = "STUDIO-Horizon API",
    version: str = "1.0.0",
    description: str = "Distributed AI media infrastructure — async orchestration platform",
) -> FastAPI:
    """
    Create and configure a FastAPI application instance.

    Returns:
        Configured FastAPI application, ready to serve (uvicorn.run).
    """
    app = FastAPI(
        title=title,
        version=version,
        description=description,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    # ── Middleware ────────────────────────────────────────────────────────
    _add_middleware(app)

    # ── Routers ───────────────────────────────────────────────────────────
    _add_routers(app)

    # ── Error Handlers ────────────────────────────────────────────────────
    add_error_handlers(app)

    # ── Lifecycle ─────────────────────────────────────────────────────────
    _add_lifecycle(app)

    return app


def _add_middleware(app: FastAPI) -> None:
    """Register middleware in order (last added = first executed)."""
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.API_CORS_ORIGINS.split(","),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(TimingMiddleware)


def _add_routers(app: FastAPI) -> None:
    """Register all API routers."""
    app.include_router(health_router)
    app.include_router(jobs_router)
    app.include_router(clips_router)
    app.include_router(artifacts_router)
    app.include_router(metrics_router)


def _add_lifecycle(app: FastAPI) -> None:
    """Register startup and shutdown event handlers."""

    @app.on_event("startup")
    async def startup() -> None:
        await on_startup()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        await on_shutdown()
