"""Account endpoints.

  POST /api/v1/auth/register              create account + sign in
  POST /api/v1/auth/login                 sign in
  POST /api/v1/auth/logout                end this session
  GET  /api/v1/auth/me                    current account
  POST /api/v1/auth/password              change password (ends all sessions,
                                          issues a fresh one)
  POST /api/v1/auth/sessions/revoke-others  sign out every other device
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, Response, status

from api.dependencies.auth import get_auth_service, get_current_user, session_token
from api.schemas.auth import (
    LoginRequest,
    PasswordChangeRequest,
    RegisterRequest,
    RevokedSessionsResponse,
    UserResponse,
)
from api.services.auth_service import AuthError, AuthService, user_public
from infrastructure.database.models import User

from ..versioning import v1_router

auth_router = v1_router(tags=["Auth"])


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _user_agent(request: Request) -> str | None:
    return request.headers.get("user-agent")


def _raise(exc: AuthError) -> None:
    headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
    raise HTTPException(status_code=exc.status_code, detail=exc.message, headers=headers) from exc


def _set_session_cookie(response: Response, service: AuthService, token: str) -> None:
    response.set_cookie(value=token, **service.sessions.policy.cookie_kwargs())
    response.headers["Cache-Control"] = "no-store"


@auth_router.post("/auth/register", response_model=UserResponse,
                  status_code=status.HTTP_201_CREATED, summary="Create an account")
async def register(
    body: RegisterRequest, request: Request, response: Response,
    service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    try:
        result = await service.register(
            email=body.email, password=body.password, display_name=body.display_name,
            ip=_client_ip(request), user_agent=_user_agent(request),
        )
    except AuthError as exc:
        _raise(exc)
    _set_session_cookie(response, service, result.token)
    return UserResponse(**user_public(result.user))


@auth_router.post("/auth/login", response_model=UserResponse, summary="Sign in")
async def login(
    body: LoginRequest, request: Request, response: Response,
    service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    try:
        result = await service.login(
            email=body.email, password=body.password, ip=_client_ip(request),
            user_agent=_user_agent(request), previous_token=session_token(request),
        )
    except AuthError as exc:
        _raise(exc)
    _set_session_cookie(response, service, result.token)
    return UserResponse(**user_public(result.user))


@auth_router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT,
                  summary="Sign out of this session")
async def logout(
    request: Request, service: AuthService = Depends(get_auth_service),
) -> Response:
    await service.logout(session_token(request))
    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    response.delete_cookie(**service.sessions.policy.delete_cookie_kwargs())
    response.headers["Cache-Control"] = "no-store"
    return response


@auth_router.get("/auth/me", response_model=UserResponse, summary="Current account")
def me(response: Response, user: User = Depends(get_current_user)) -> UserResponse:
    response.headers["Cache-Control"] = "no-store"
    return UserResponse(**user_public(user))


@auth_router.post("/auth/password", response_model=UserResponse,
                  summary="Change password; signs out every other session")
async def change_password(
    body: PasswordChangeRequest, request: Request, response: Response,
    user: User = Depends(get_current_user),
    service: AuthService = Depends(get_auth_service),
) -> UserResponse:
    try:
        result = await service.change_password(
            user=user, current_password=body.current_password,
            new_password=body.new_password, user_agent=_user_agent(request),
        )
    except AuthError as exc:
        _raise(exc)
    _set_session_cookie(response, service, result.token)
    return UserResponse(**user_public(result.user))


@auth_router.post("/auth/sessions/revoke-others", response_model=RevokedSessionsResponse,
                  summary="Sign out every other device")
async def revoke_others(
    request: Request, user: User = Depends(get_current_user),
    service: AuthService = Depends(get_auth_service),
) -> RevokedSessionsResponse:
    revoked = await service.revoke_other_sessions(user, request.state.session_token)
    return RevokedSessionsResponse(revoked=revoked)
