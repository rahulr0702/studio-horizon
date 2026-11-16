"""Database-backed ``SessionStore`` (``user_sessions`` table).

Shared by every API process and worker that points at the same database, so
sessions survive restarts and logout/revocation is visible everywhere at once.
Timestamps are stored as naive UTC (the columns are ``TIMESTAMP WITHOUT TIME
ZONE``) and returned as aware UTC.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import delete, update
from sqlalchemy.orm import sessionmaker

from infrastructure.database.models import UserSession

from .sessions import SessionManager, SessionPolicy, SessionRecord, as_utc


def _naive_utc(value: datetime) -> datetime:
    return as_utc(value).replace(tzinfo=None)


def _to_record(row: UserSession) -> SessionRecord:
    return SessionRecord(
        token_hash=row.token_hash,
        user_id=row.user_id,
        created_at=as_utc(row.created_at),
        last_seen_at=as_utc(row.last_seen_at),
        expires_at=as_utc(row.expires_at),
        user_agent=row.user_agent,
    )


class DatabaseSessionStore:
    def __init__(self, engine) -> None:
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def add(self, record: SessionRecord) -> None:
        with self._sessions() as session:
            session.add(
                UserSession(
                    token_hash=record.token_hash,
                    user_id=record.user_id,
                    created_at=_naive_utc(record.created_at),
                    last_seen_at=_naive_utc(record.last_seen_at),
                    expires_at=_naive_utc(record.expires_at),
                    user_agent=record.user_agent,
                )
            )
            session.commit()

    def get(self, token_hash: str) -> SessionRecord | None:
        with self._sessions() as session:
            row = session.get(UserSession, token_hash)
            return _to_record(row) if row is not None else None

    def touch(self, token_hash: str, last_seen_at: datetime, expires_at: datetime) -> None:
        with self._sessions() as session:
            session.execute(
                update(UserSession)
                .where(UserSession.token_hash == token_hash)
                .values(
                    last_seen_at=_naive_utc(last_seen_at),
                    expires_at=_naive_utc(expires_at),
                )
            )
            session.commit()

    def delete(self, token_hash: str) -> bool:
        with self._sessions() as session:
            result = session.execute(
                delete(UserSession).where(UserSession.token_hash == token_hash)
            )
            session.commit()
            return (result.rowcount or 0) > 0

    def delete_for_user(self, user_id: str, *, except_hash: str | None = None) -> int:
        with self._sessions() as session:
            statement = delete(UserSession).where(UserSession.user_id == user_id)
            if except_hash is not None:
                statement = statement.where(UserSession.token_hash != except_hash)
            result = session.execute(statement)
            session.commit()
            return result.rowcount or 0

    def delete_expired(self, now: datetime) -> int:
        with self._sessions() as session:
            result = session.execute(
                delete(UserSession).where(UserSession.expires_at <= _naive_utc(now))
            )
            session.commit()
            return result.rowcount or 0


def database_session_manager(engine, policy: SessionPolicy | None = None) -> SessionManager:
    return SessionManager(DatabaseSessionStore(engine), policy)


__all__ = ["DatabaseSessionStore", "database_session_manager"]
