"""Request/response schemas for /api/v1/auth.

Request models use ``extra="forbid"``: a body carrying ``is_admin``, ``plan``
or any other unknown field is rejected with 422 rather than silently ignored.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Generous transport limits; the password policy (10-128 chars) is applied by
# the service so its messages stay user-friendly. These only bound work.
_MAX_EMAIL = 320
_MAX_PASSWORD_INPUT = 1024


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)


class RegisterRequest(_Strict):
    email: str = Field(..., max_length=_MAX_EMAIL)
    password: str = Field(..., max_length=_MAX_PASSWORD_INPUT)
    display_name: str | None = Field(None, max_length=120)
    accept_terms: bool = Field(
        ..., description="Must be true: the user accepts the Terms and Privacy Policy."
    )

    @field_validator("accept_terms")
    @classmethod
    def _must_accept(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("You must accept the Terms and Privacy Policy.")
        return value


class LoginRequest(_Strict):
    email: str = Field(..., max_length=_MAX_EMAIL)
    password: str = Field(..., max_length=_MAX_PASSWORD_INPUT)


class PasswordChangeRequest(_Strict):
    current_password: str = Field(..., max_length=_MAX_PASSWORD_INPUT)
    new_password: str = Field(..., max_length=_MAX_PASSWORD_INPUT)


class UserResponse(BaseModel):
    id: str
    email: str
    display_name: str | None = None
    plan: str
    plan_name: str
    is_admin: bool
    created_at: datetime | None = None
    last_login_at: datetime | None = None


class RevokedSessionsResponse(BaseModel):
    revoked: int
