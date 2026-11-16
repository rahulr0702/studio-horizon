"""Registration, login, logout and password change.

Cost ordering for every credential check:
  1. In-memory rate limits (per IP, per email or per user): rejected requests
     never reach the database or the hasher.
  2. A slot on the bounded hashing pool is reserved up front; if none is free
     the request gets 503 immediately instead of queueing.
  3. Account lockout (database, shared by all processes) is checked before
     hashing.
  4. scrypt runs on dedicated threads, never on the event loop. Unknown
     accounts get a dummy hash of equal cost, so timing does not reveal
     whether an email is registered.

Database calls run in Starlette's thread pool for the same reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime

from starlette.concurrency import run_in_threadpool

from infrastructure.auth import passwords
from infrastructure.auth.db_session_store import database_session_manager
from infrastructure.auth.rate_limit import HashingGate, HashingSaturated, SlidingWindowLimiter
from infrastructure.auth.sessions import SessionManager, as_utc, predates, utcnow
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.models import User
from infrastructure.database.users import (
    DuplicateEmailError,
    InvalidEmailError,
    UserRepository,
    normalize_email,
)
from infrastructure.plans import get_plan

log = logging.getLogger("horizon.api.auth")

# Process-wide: hashing capacity is a property of the machine, not of an app.
_HASHING_GATE = HashingGate(passwords.MAX_CONCURRENT_HASHES, max(0, cfg.AUTH_HASH_QUEUE))


class AuthError(Exception):
    status_code = 400

    def __init__(self, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


class InvalidCredentials(AuthError):
    status_code = 401


class RateLimited(AuthError):
    status_code = 429


class ServiceBusy(AuthError):
    status_code = 503


class RegistrationClosed(AuthError):
    status_code = 403


class EmailTaken(AuthError):
    status_code = 409


class InvalidInput(AuthError):
    status_code = 422


class WrongCurrentPassword(AuthError):
    status_code = 400


GENERIC_LOGIN_FAILURE = "Incorrect email or password."
TOO_MANY_ATTEMPTS = "Too many attempts. Please wait and try again."
BUSY = "The sign-in service is busy. Please try again in a few seconds."


@dataclass
class AuthResult:
    user: User
    token: str


def user_public(user: User) -> dict:
    plan = get_plan(user.plan)
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "plan": plan.key,
        "plan_name": plan.display_name,
        "is_admin": bool(user.is_admin),
        "created_at": user.created_at,
        "last_login_at": user.last_login_at,
    }


class AuthService:
    def __init__(
        self,
        engine,
        *,
        config=cfg,
        gate: HashingGate | None = None,
        sessions: SessionManager | None = None,
    ) -> None:
        self.config = config
        self.users = UserRepository(engine)
        self.sessions = sessions or database_session_manager(engine)
        self.gate = gate or _HASHING_GATE
        self.login_by_ip = SlidingWindowLimiter(
            max(1, config.AUTH_LOGIN_LIMIT_PER_IP), max(1, config.AUTH_LOGIN_IP_WINDOW_SECONDS))
        self.login_by_email = SlidingWindowLimiter(
            max(1, config.AUTH_LOGIN_LIMIT_PER_EMAIL),
            max(1, config.AUTH_LOGIN_EMAIL_WINDOW_SECONDS))
        self.register_by_ip = SlidingWindowLimiter(
            max(1, config.AUTH_REGISTER_LIMIT_PER_IP),
            max(1, config.AUTH_REGISTER_IP_WINDOW_SECONDS))
        self.password_change_by_user = SlidingWindowLimiter(
            max(1, config.AUTH_PASSWORD_CHANGE_LIMIT),
            max(1, config.AUTH_PASSWORD_CHANGE_WINDOW_SECONDS))

    # ── helpers ──────────────────────────────────────────────────────────
    @staticmethod
    def _now() -> datetime:
        return utcnow()

    def _reserve_hash_slot(self) -> None:
        if not self.gate.try_acquire():
            raise ServiceBusy(BUSY, retry_after=2)

    def _check_limits(self, *pairs: tuple[SlidingWindowLimiter, str]) -> None:
        wait = max(limiter.retry_after(key) for limiter, key in pairs)
        if wait:
            raise RateLimited(TOO_MANY_ATTEMPTS, retry_after=wait)
        for limiter, key in pairs:
            limiter.hit(key)

    def _locked_for(self, user: User, now: datetime) -> int:
        if user.locked_until is None:
            return 0
        remaining = (as_utc(user.locked_until) - now).total_seconds()
        return int(remaining) + 1 if remaining > 0 else 0

    async def _start_session(self, user_id: str, user_agent: str | None) -> str:
        token, _ = await run_in_threadpool(
            lambda: self.sessions.create(user_id, user_agent=user_agent)
        )
        return token

    # ── registration ─────────────────────────────────────────────────────
    async def register(
        self, *, email: str, password: str, display_name: str | None,
        ip: str, user_agent: str | None,
    ) -> AuthResult:
        if not self.config.REGISTRATION_OPEN:
            raise RegistrationClosed("Registration is currently closed.")
        self._check_limits((self.register_by_ip, f"ip:{ip}"))
        try:
            normalized = normalize_email(email)
        except InvalidEmailError as exc:
            raise InvalidInput(str(exc)) from exc
        try:
            passwords.validate_password_policy(password, email=normalized)
        except passwords.PasswordPolicyError as exc:
            raise InvalidInput(str(exc)) from exc
        if await run_in_threadpool(self.users.get_by_email, normalized) is not None:
            raise EmailTaken("An account with this email already exists. Sign in instead.")

        try:
            hashed = await self.gate.run_with_slot(passwords.hash_password, password)
        except HashingSaturated as exc:
            raise ServiceBusy(BUSY, retry_after=2) from exc

        now = self._now()
        try:
            user = await run_in_threadpool(
                lambda: self.users.create_user(
                    email=normalized, password_hash=hashed,
                    terms_accepted_at=now, display_name=display_name,
                )
            )
        except DuplicateEmailError as exc:
            raise EmailTaken("An account with this email already exists. Sign in instead.") from exc
        token = await self._start_session(user.id, user_agent)
        log.info("Account registered", extra={"user_id": user.id})
        return AuthResult(user=user, token=token)

    # ── login ────────────────────────────────────────────────────────────
    async def login(
        self, *, email: str, password: str, ip: str,
        user_agent: str | None, previous_token: str | None,
    ) -> AuthResult:
        email_key = "e:" + (email or "").strip().lower()[:320]
        self._check_limits((self.login_by_ip, f"ip:{ip}"), (self.login_by_email, email_key))
        self._reserve_hash_slot()
        try:
            user = await run_in_threadpool(self.users.get_by_email, email)
            now = self._now()
            if user is not None:
                locked = self._locked_for(user, now)
                if locked:
                    raise RateLimited(TOO_MANY_ATTEMPTS, retry_after=locked)
            if user is None or not user.is_active:
                await self.gate.run(passwords.dummy_verify)
                raise InvalidCredentials(GENERIC_LOGIN_FAILURE)
            ok = await self.gate.run(passwords.verify_password, password, user.password_hash)
            upgraded = None
            if ok and passwords.needs_rehash(user.password_hash):
                upgraded = await self.gate.run(passwords.hash_password, password)
        finally:
            self.gate.release()

        if not ok:
            await run_in_threadpool(
                lambda: self.users.record_failed_login(
                    user.id, now=now,
                    threshold=self.config.ACCOUNT_LOCKOUT_THRESHOLD,
                    lock_minutes=self.config.ACCOUNT_LOCKOUT_MINUTES,
                )
            )
            raise InvalidCredentials(GENERIC_LOGIN_FAILURE)

        await run_in_threadpool(
            lambda: self.users.record_successful_login(
                user.id, now=now, new_password_hash=upgraded)
        )
        self.login_by_email.reset(email_key)
        if previous_token:  # no session fixation: the old cookie dies here
            await run_in_threadpool(self.sessions.revoke, previous_token)
        purged = await run_in_threadpool(self.sessions.purge_expired)
        if purged:
            log.info("Purged expired sessions", extra={"count": purged})
        token = await self._start_session(user.id, user_agent)
        fresh = await run_in_threadpool(self.users.get_by_id, user.id)
        return AuthResult(user=fresh or user, token=token)

    # ── session lookup / logout ──────────────────────────────────────────
    def resolve(self, token: str | None) -> User | None:
        """Sync: the user for a session cookie, or None (revokes dead sessions)."""
        record = self.sessions.resolve(token)
        if record is None:
            return None
        user = self.users.get_by_id(record.user_id)
        if user is None or not user.is_active or predates(record, user.password_changed_at):
            self.sessions.revoke(token)
            return None
        return user

    async def logout(self, token: str | None) -> None:
        if token:
            await run_in_threadpool(self.sessions.revoke, token)

    async def revoke_other_sessions(self, user: User, current_token: str) -> int:
        return await run_in_threadpool(
            lambda: self.sessions.revoke_all(user.id, except_token=current_token))

    # ── password change ──────────────────────────────────────────────────
    async def change_password(
        self, *, user: User, current_password: str, new_password: str,
        user_agent: str | None,
    ) -> AuthResult:
        self._check_limits((self.password_change_by_user, f"u:{user.id}"))
        now = self._now()
        locked = self._locked_for(user, now)
        if locked:
            raise RateLimited(TOO_MANY_ATTEMPTS, retry_after=locked)
        try:
            passwords.validate_password_policy(new_password, email=user.email)
        except passwords.PasswordPolicyError as exc:
            raise InvalidInput(str(exc)) from exc
        if new_password == current_password:
            raise InvalidInput("Choose a password different from your current one.")

        self._reserve_hash_slot()
        try:
            ok = await self.gate.run(passwords.verify_password, current_password, user.password_hash)
            hashed = await self.gate.run(passwords.hash_password, new_password) if ok else None
        finally:
            self.gate.release()
        if not ok:
            await run_in_threadpool(
                lambda: self.users.record_failed_login(
                    user.id, now=now,
                    threshold=self.config.ACCOUNT_LOCKOUT_THRESHOLD,
                    lock_minutes=self.config.ACCOUNT_LOCKOUT_MINUTES,
                )
            )
            raise WrongCurrentPassword("Your current password is incorrect.")

        await run_in_threadpool(
            lambda: self.users.set_password(user.id, password_hash=hashed, now=now))
        revoked = await run_in_threadpool(self.sessions.revoke_all, user.id)
        token = await self._start_session(user.id, user_agent)
        log.info("Password changed", extra={"user_id": user.id, "sessions_revoked": revoked})
        fresh = await run_in_threadpool(self.users.get_by_id, user.id)
        return AuthResult(user=fresh or user, token=token)
