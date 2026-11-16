"""Signed-in user dependencies.

``get_current_user`` and ``require_admin`` are plain (sync) functions, so
FastAPI runs their database lookups in the thread pool, off the event loop.
Stage 4 attaches ``get_current_user`` plus ownership checks to the
job/clip/artifact routes.
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Depends, HTTPException, Request, status

from api.services.auth_service import AuthService
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.models import User

log = logging.getLogger("horizon.api.auth")
MIN_METRICS_TOKEN_LENGTH = 32


def get_auth_service(request: Request) -> AuthService:
    return request.app.state.auth


def session_token(request: Request) -> str | None:
    service: AuthService = request.app.state.auth
    return request.cookies.get(service.sessions.policy.cookie_name)


def get_optional_user(request: Request) -> User | None:
    service: AuthService = request.app.state.auth
    token = session_token(request)
    user = service.resolve(token) if token else None
    if user is not None:
        request.state.user = user
        request.state.session_token = token
    return user


def get_current_user(request: Request) -> User:
    user = get_optional_user(request)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to continue.",
        )
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Administrator access required.")
    return user


def _metrics_token_matches(request: Request) -> bool:
    expected = cfg.METRICS_TOKEN or ""
    if len(expected) < MIN_METRICS_TOKEN_LENGTH:
        if expected:
            log.warning("HORIZON_METRICS_TOKEN ignored: shorter than %d characters",
                        MIN_METRICS_TOKEN_LENGTH)
        return False
    header = request.headers.get("authorization", "")
    scheme, _, supplied = header.partition(" ")
    if scheme.lower() != "bearer" or not supplied:
        return False
    return hmac.compare_digest(supplied.strip().encode(), expected.encode())


def require_metrics_access(request: Request) -> None:
    """Prometheus bearer token, or a signed-in administrator."""
    if _metrics_token_matches(request):
        return
    user = get_optional_user(request)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Metrics require a token or an administrator session.")
    if not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN,
                            detail="Administrator access required.")
