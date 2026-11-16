"""Account persistence.

Privilege safety: ``create_user`` has no ``plan`` or ``is_admin`` parameter.
Every account starts as a Free, non-admin user; changing either column is an
operator action (CLI, a later stage), never something request data reaches.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from .models import User

MAX_EMAIL_LENGTH = 320
_EMAIL_RE = re.compile(r"[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}")


class InvalidEmailError(ValueError):
    """The email address is malformed. ``str(exc)`` is user-safe."""


class DuplicateEmailError(ValueError):
    """An account with this email already exists."""


def normalize_email(email: object) -> str:
    """Trim and lower-case an email; raise ``InvalidEmailError`` if malformed.

    Deliberately simple: deliverability is proven by verification email in
    the pre-launch batch, not by regex.
    """
    if not isinstance(email, str):
        raise InvalidEmailError("Enter a valid email address.")
    value = email.strip().lower()
    if (
        not value
        or len(value) > MAX_EMAIL_LENGTH
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        or _EMAIL_RE.fullmatch(value) is None
        or ".." in value.split("@", 1)[1]
    ):
        raise InvalidEmailError("Enter a valid email address.")
    return value


def _naive_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


class UserRepository:
    def __init__(self, engine) -> None:
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def create_user(
        self,
        *,
        email: str,
        password_hash: str,
        terms_accepted_at: datetime,
        display_name: Optional[str] = None,
    ) -> User:
        """Create a Free, non-admin account. The caller hashes the password."""
        if not password_hash or not password_hash.startswith("scrypt$"):
            raise ValueError("password_hash must be a hash, never a raw password")
        normalized = normalize_email(email)
        name = (display_name or "").strip()[:120] or None
        user = User(
            email=normalized,
            password_hash=password_hash,
            display_name=name,
            plan="free",
            is_admin=False,
            is_active=True,
            terms_accepted_at=_naive_utc(terms_accepted_at),
        )
        with self._sessions() as session:
            session.add(user)
            try:
                session.commit()
            except IntegrityError as exc:
                session.rollback()
                if self.get_by_email(normalized) is not None:
                    raise DuplicateEmailError(
                        "An account with this email already exists."
                    ) from exc
                raise
            return user

    # ── Login bookkeeping (no privilege columns are ever touched here) ──────
    def record_failed_login(
        self, user_id: str, *, now: datetime, threshold: int, lock_minutes: int
    ) -> Optional[datetime]:
        """Count a failure; lock the account when the threshold is reached.

        Runs as one transaction with a row lock (PostgreSQL; SQLite serialises
        writers), so concurrent failures across processes are all counted.
        Returns the new ``locked_until`` when this failure triggered a lock.
        """
        moment = _naive_utc(now)
        with self._sessions() as session:
            user = session.get(User, user_id, with_for_update=True)
            if user is None:
                return None
            user.failed_login_count = (user.failed_login_count or 0) + 1
            locked = None
            if user.failed_login_count >= max(1, threshold):
                locked = moment + timedelta(minutes=max(1, lock_minutes))
                user.locked_until = locked
                user.failed_login_count = 0
            session.commit()
            return locked

    def record_successful_login(
        self, user_id: str, *, now: datetime, new_password_hash: Optional[str] = None
    ) -> None:
        """Reset failure state; optionally store an upgraded password hash."""
        with self._sessions() as session:
            user = session.get(User, user_id, with_for_update=True)
            if user is None:
                return
            user.failed_login_count = 0
            user.locked_until = None
            user.last_login_at = _naive_utc(now)
            if new_password_hash:
                if not new_password_hash.startswith("scrypt$"):
                    raise ValueError("new_password_hash must be a hash")
                user.password_hash = new_password_hash
            session.commit()

    def set_password(self, user_id: str, *, password_hash: str, now: datetime) -> None:
        if not password_hash or not password_hash.startswith("scrypt$"):
            raise ValueError("password_hash must be a hash, never a raw password")
        with self._sessions() as session:
            user = session.get(User, user_id, with_for_update=True)
            if user is None:
                raise LookupError("user not found")
            user.password_hash = password_hash
            user.password_changed_at = _naive_utc(now)
            user.failed_login_count = 0
            user.locked_until = None
            session.commit()

    def get_by_id(self, user_id: str) -> Optional[User]:
        if not user_id:
            return None
        with self._sessions() as session:
            return session.get(User, user_id)

    def get_by_email(self, email: str) -> Optional[User]:
        try:
            normalized = normalize_email(email)
        except InvalidEmailError:
            return None
        with self._sessions() as session:
            return session.scalars(
                select(User).where(User.email == normalized)
            ).first()
