"""
api/app.py

FastAPI application factory for ReelIQ by Studio Horizon.

Creates and configures a FastAPI instance with:
  - Versioned API routers
  - CORS, request ID, timing, and security-header middleware
  - Global error handlers
  - Startup/shutdown lifecycle hooks
  - Built React frontend (when ``frontend/dist`` exists)
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from infrastructure.config import default_infra_config as cfg

from .lifecycle.startup import on_startup
from .lifecycle.shutdown import on_shutdown
from .middleware.error_handler import add_error_handlers
from .middleware.request_id import RequestIDMiddleware
from .middleware.timing import TimingMiddleware
from .middleware.upload_guard import UploadGuardMiddleware
from .security import CLIENT_HEADER, add_csrf_protection, allowed_origins
from .routers.auth import auth_router
from .routers.usage import usage_router
from .routers.capabilities import capabilities_router
from .routers.health import health_router
from .routers.jobs import jobs_router
from .routers.clips import clips_router
from .routers.captions import captions_router
from .routers.artifacts import artifacts_router
from .routers.metrics import metrics_router

_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def create_app(
    title: str | None = None,
    version: str | None = None,
    description: str | None = None,
) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    app = FastAPI(
        title=title or f"{cfg.APP_NAME} API",
        version=version or cfg.APP_VERSION,
        description=description
        or (
            "ReelIQ by Studio Horizon - upload a video, transcribe it, "
            "find its strongest moments, edit the clips, and download real MP4s."
        ),
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    from api.services.auth_service import AuthService
    from infrastructure.database.repository import default_repository

    # Per-app auth state (rate-limit windows); hashing capacity is process-wide.
    app.state.auth = AuthService(default_repository.engine)

    _add_middleware(app)
    _add_routers(app)
    add_error_handlers(app)
    _add_frontend(app)
    _add_lifecycle(app)

    return app


def _add_middleware(app: FastAPI) -> None:
    """Register middleware in order (last added = first executed)."""
    origins = allowed_origins()
    # Innermost: runs after request IDs are assigned and after CORS preflight.
    add_csrf_protection(app, origins)
    # Session + size check before the multipart body is read.
    app.add_middleware(UploadGuardMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,  # explicit list only; never "*" with cookies
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Accept", "Content-Type", "Range", "X-Request-ID", CLIENT_HEADER],
        expose_headers=["X-Request-ID", "Content-Range", "Accept-Ranges",
                        "Content-Disposition", "Retry-After"],
        max_age=600,
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(TimingMiddleware)

    @app.middleware("http")
    async def security_headers(request, call_next):  # noqa: ANN001
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        return response


def _add_routers(app: FastAPI) -> None:
    """Register all API routers."""
    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(usage_router)
    app.include_router(capabilities_router)
    app.include_router(jobs_router)
    app.include_router(clips_router)
    app.include_router(captions_router)
    # The OFL font files the renderer burns in, so preview == export.
    app.mount("/api/v1/fonts", StaticFiles(directory=_FONTS_DIR), name="fonts")
    app.include_router(artifacts_router)
    app.include_router(metrics_router)


_FONTS_DIR = Path(__file__).resolve().parents[1] / "assets" / "fonts"


def _add_frontend(app: FastAPI) -> None:
    """Serve the built React app, with a client-side-routing fallback."""
    if not _FRONTEND_DIST.is_dir():
        return

    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    root = _FRONTEND_DIST.resolve()

    @app.get("/{full_path:path}", include_in_schema=False)
    async def frontend(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")

        if full_path:
            candidate = (root / full_path).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                candidate = None
            if candidate is not None and candidate.is_file():
                return FileResponse(candidate)

        index = root / "index.html"
        if index.is_file():
            return FileResponse(
                index,
                media_type="text/html",
                headers={"Cache-Control": "no-cache"},
            )
        raise HTTPException(status_code=404, detail="Frontend not built")


def _add_lifecycle(app: FastAPI) -> None:
    """Register startup and shutdown event handlers."""

    @app.on_event("startup")
    async def startup() -> None:
        await on_startup()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        await on_shutdown()
