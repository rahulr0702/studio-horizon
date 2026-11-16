"""Cross-origin policy: CORS allowlist and CSRF protection.

CSRF defence for cookie sessions, layered:
  1. ``SameSite=Lax`` session cookie (no cookie on cross-site POST/PATCH/DELETE).
  2. Every state-changing ``/api/`` request must send ``X-ReelIQ-Client``.
     Browsers only let a cross-origin page add a custom header after a CORS
     preflight, and preflights only succeed for allowlisted origins.
  3. If the browser sends ``Origin`` (or ``Sec-Fetch-Site``), it must be this
     site or an allowlisted origin.

There are no state-changing GET endpoints, so safe methods are exempt.
"""

from __future__ import annotations

import logging
import uuid
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from infrastructure.config import default_infra_config as cfg

CLIENT_HEADER = "X-ReelIQ-Client"
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")  # Vite dev server
_DEV_ENVS = ("development", "dev", "local", "test")

log = logging.getLogger("horizon.api.security")


def _normalise_origin(value: str) -> str | None:
    parts = urlsplit(value.strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment or parts.username:
        return None
    host = parts.hostname.lower()
    default_port = 443 if parts.scheme == "https" else 80
    port = f":{parts.port}" if parts.port and parts.port != default_port else ""
    return f"{parts.scheme}://{host}{port}"


def allowed_origins(config=cfg) -> list[str]:
    """Explicit origins allowed to make credentialed cross-origin calls."""
    origins: list[str] = []
    for raw in (config.API_CORS_ORIGINS or "").split(","):
        raw = raw.strip()
        if not raw:
            continue
        if raw == "*":
            log.warning("Ignoring HORIZON_API_CORS_ORIGINS='*': wildcards cannot be "
                        "used with session cookies. List exact origins instead.")
            continue
        origin = _normalise_origin(raw)
        if origin is None:
            log.warning("Ignoring invalid CORS origin %r", raw)
            continue
        if origin not in origins:
            origins.append(origin)
    if not origins and config.APP_ENV.strip().lower() in _DEV_ENVS:
        origins = list(DEV_ORIGINS)
    return origins


def _request_origin(request: Request) -> str | None:
    host = request.headers.get("host")
    if not host:
        return None
    return _normalise_origin(f"{request.url.scheme}://{host}")


def _reject(request: Request, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={
            "error": {
                "code": "csrf_rejected",
                "message": message,
                "request_id": getattr(request.state, "request_id", str(uuid.uuid4())),
            }
        },
    )


def add_csrf_protection(app: FastAPI, origins: list[str]) -> None:
    trusted = set(origins)

    @app.middleware("http")
    async def csrf_guard(request: Request, call_next):  # noqa: ANN001
        if request.method in UNSAFE_METHODS and request.url.path.startswith("/api/"):
            client = request.headers.get(CLIENT_HEADER, "").strip()
            if not client or len(client) > 64:
                return _reject(request, f"Missing {CLIENT_HEADER} header.")
            origin_header = request.headers.get("origin")
            if origin_header is not None:
                origin = _normalise_origin(origin_header) if origin_header != "null" else None
                if origin is None or (
                    origin != _request_origin(request) and origin not in trusted
                ):
                    return _reject(request, "Cross-origin request blocked.")
            elif request.headers.get("sec-fetch-site", "").lower() == "cross-site":
                return _reject(request, "Cross-origin request blocked.")
        return await call_next(request)
