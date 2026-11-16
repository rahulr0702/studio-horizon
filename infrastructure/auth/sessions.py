"""Server-side login sessions.

Design:
  * The browser holds an opaque random token in an HttpOnly cookie.
  * Only ``sha256(token)`` is persisted, so a database leak does not yield
    usable sessions.
  * Every session has a sliding idle timeout and a hard absolute lifetime.
  * Revocation is immediate: the record is deleted (logout, password change,
    account deactivation), and ``predates`` lets callers reject any session
    created before the user's last password change as defence in depth.

Persistence is behind the ``SessionStore`` protocol. ``InMemorySessionStore``
backs the unit tests; the database store is added in stage 2.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from infrastructure.config import default_infra_config as cfg

TOKEN_BYTES = 32
# secrets.token_urlsafe(32) -> 43 URL-safe base64 characters.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}")
_MAX_USER_AGENT = 256
# Tolerated clock skew for records created by another process.
_FUTURE_SKEW = timedelta(minutes=5)

SECURE_COOKIE_NAME = "__Host-reeliq_session"  # browser enforces Secure, Path=/, no Domain
INSECURE_COOKIE_NAME = "reeliq_session"       # local http development only


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(value: datetime) -> datetime:
    """Treat naive datetimes (SQLite round-trips) as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionPolicy:
    idle_timeout: timedelta
    absolute_lifetime: timedelta
    touch_interval: timedelta
    secure_cookie: bool

    @property
    def cookie_name(self) -> str:
        return SECURE_COOKIE_NAME if self.secure_cookie else INSECURE_COOKIE_NAME

    def cookie_kwargs(self) -> dict[str, Any]:
        """Arguments for Starlette ``Response.set_cookie`` (minus the value)."""
        return {
            "key": self.cookie_name,
            "max_age": int(self.absolute_lifetime.total_seconds()),
            "path": "/",
            "secure": self.secure_cookie,
            "httponly": True,
            "samesite": "lax",
        }

    def delete_cookie_kwargs(self) -> dict[str, Any]:
        """Arguments for ``Response.delete_cookie``; must match the set call."""
        return {
            "key": self.cookie_name,
            "path": "/",
            "secure": self.secure_cookie,
            "httponly": True,
            "samesite": "lax",
        }


_PRODUCTION_ENVS = ("production", "prod")


def _resolve_secure_flag(override: str, app_env: str) -> bool:
    if app_env.strip().lower() in _PRODUCTION_ENVS:
        return True  # never overridable in production
    value = (override or "").strip().lower()
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    return app_env.strip().lower() not in ("development", "dev", "local", "test")


def policy_from_config(config: Any = cfg) -> SessionPolicy:
    idle = timedelta(hours=max(1, int(config.SESSION_IDLE_HOURS)))
    absolute = timedelta(hours=max(1, int(config.SESSION_ABSOLUTE_HOURS)))
    return SessionPolicy(
        idle_timeout=min(idle, absolute),
        absolute_lifetime=absolute,
        touch_interval=timedelta(
            seconds=max(0, int(config.SESSION_TOUCH_INTERVAL_SECONDS))
        ),
        secure_cookie=_resolve_secure_flag(
            config.SESSION_COOKIE_SECURE_OVERRIDE, config.APP_ENV
        ),
    )


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------
def new_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def is_well_formed_token(token: Any) -> bool:
    return isinstance(token, str) and _TOKEN_RE.fullmatch(token) is not None


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


# ---------------------------------------------------------------------------
# Records and storage
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SessionRecord:
    token_hash: str
    user_id: str
    created_at: datetime
    last_seen_at: datetime
    expires_at: datetime
    user_agent: str | None = None


class SessionStore(Protocol):
    def add(self, record: SessionRecord) -> None: ...
    def get(self, token_hash: str) -> SessionRecord | None: ...
    def touch(self, token_hash: str, last_seen_at: datetime, expires_at: datetime) -> None: ...
    def delete(self, token_hash: str) -> bool: ...
    def delete_for_user(self, user_id: str, *, except_hash: str | None = None) -> int: ...
    def delete_expired(self, now: datetime) -> int: ...


class InMemorySessionStore:
    """Thread-safe in-process store (tests and single-process tooling)."""

    def __init__(self) -> None:
        self._records: dict[str, SessionRecord] = {}
        self._lock = threading.Lock()

    def add(self, record: SessionRecord) -> None:
        with self._lock:
            self._records[record.token_hash] = record

    def get(self, token_hash: str) -> SessionRecord | None:
        with self._lock:
            return self._records.get(token_hash)

    def touch(self, token_hash: str, last_seen_at: datetime, expires_at: datetime) -> None:
        with self._lock:
            record = self._records.get(token_hash)
            if record is not None:
                self._records[token_hash] = replace(
                    record, last_seen_at=last_seen_at, expires_at=expires_at
                )

    def delete(self, token_hash: str) -> bool:
        with self._lock:
            return self._records.pop(token_hash, None) is not None

    def delete_for_user(self, user_id: str, *, except_hash: str | None = None) -> int:
        with self._lock:
            doomed = [
                key
                for key, record in self._records.items()
                if record.user_id == user_id and key != except_hash
            ]
            for key in doomed:
                del self._records[key]
            return len(doomed)

    def delete_expired(self, now: datetime) -> int:
        with self._lock:
            doomed = [
                key for key, record in self._records.items()
                if as_utc(record.expires_at) <= now
            ]
            for key in doomed:
                del self._records[key]
            return len(doomed)


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class SessionManager:
    def __init__(self, store: SessionStore, policy: SessionPolicy | None = None) -> None:
        self._store = store
        self.policy = policy or policy_from_config()

    def _expiry(self, created_at: datetime, last_seen_at: datetime) -> datetime:
        return min(
            as_utc(last_seen_at) + self.policy.idle_timeout,
            as_utc(created_at) + self.policy.absolute_lifetime,
        )

    def create(
        self,
        user_id: str,
        *,
        user_agent: str | None = None,
        now: datetime | None = None,
    ) -> tuple[str, SessionRecord]:
        """Start a session. Returns the raw token (cookie value) and record."""
        if not user_id:
            raise ValueError("user_id is required")
        moment = as_utc(now or utcnow())
        token = new_token()
        record = SessionRecord(
            token_hash=hash_token(token),
            user_id=user_id,
            created_at=moment,
            last_seen_at=moment,
            expires_at=self._expiry(moment, moment),
            user_agent=(user_agent or "")[:_MAX_USER_AGENT] or None,
        )
        self._store.add(record)
        return token, record

    def resolve(self, token: Any, *, now: datetime | None = None) -> SessionRecord | None:
        """Return the live session for a cookie value, or None.

        Malformed tokens are rejected before any store lookup. Expired
        sessions are deleted on sight. ``last_seen_at`` slides at most once
        per ``touch_interval``.
        """
        if not is_well_formed_token(token):
            return None
        token_hash = hash_token(token)
        record = self._store.get(token_hash)
        if record is None:
            return None

        moment = as_utc(now or utcnow())
        created = as_utc(record.created_at)
        last_seen = as_utc(record.last_seen_at)
        if created > moment + _FUTURE_SKEW:
            self._store.delete(token_hash)
            return None
        expires = min(as_utc(record.expires_at), self._expiry(created, last_seen))
        if moment >= expires:
            self._store.delete(token_hash)
            return None

        if moment - last_seen >= self.policy.touch_interval:
            new_expiry = self._expiry(created, moment)
            self._store.touch(token_hash, moment, new_expiry)
            record = replace(record, last_seen_at=moment, expires_at=new_expiry)
        return record

    def revoke(self, token: Any) -> bool:
        if not is_well_formed_token(token):
            return False
        return self._store.delete(hash_token(token))

    def revoke_all(self, user_id: str, *, except_token: str | None = None) -> int:
        """End every session for a user (optionally keeping the current one)."""
        keep = hash_token(except_token) if is_well_formed_token(except_token) else None
        return self._store.delete_for_user(user_id, except_hash=keep)

    def purge_expired(self, *, now: datetime | None = None) -> int:
        return self._store.delete_expired(as_utc(now or utcnow()))


def predates(record: SessionRecord, moment: datetime | None) -> bool:
    """True when the session was created before ``moment`` (e.g. password change)."""
    if moment is None:
        return False
    return as_utc(record.created_at) < as_utc(moment)
