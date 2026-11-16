"""B2 stage 2: database-backed sessions (SQLite and PostgreSQL).

"Workers" are independent engines/connection pools on the same database, and
the cross-process tests use real subprocesses, so nothing is shared in memory.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import text

from infrastructure.auth import passwords
from infrastructure.auth.db_session_store import DatabaseSessionStore, database_session_manager
from infrastructure.auth.sessions import SessionPolicy, hash_token, predates
from infrastructure.database.models import init_db
from infrastructure.database.users import UserRepository

ROOT = Path(__file__).resolve().parents[2]
T0 = datetime(2026, 11, 12, 10, 0, tzinfo=timezone.utc)
POLICY = SessionPolicy(
    idle_timeout=timedelta(days=7),
    absolute_lifetime=timedelta(days=30),
    touch_interval=timedelta(minutes=5),
    secure_cookie=True,
)


@pytest.fixture
def engine(make_engine):
    e = make_engine()
    init_db(e)
    return e


@pytest.fixture
def user_ids(engine):
    repo = UserRepository(engine)
    hashed = passwords.hash_password("correct horse battery")
    return [
        repo.create_user(email=f"u{i}@example.com", password_hash=hashed,
                         terms_accepted_at=T0).id
        for i in range(2)
    ]


def _manager(engine):
    return database_session_manager(engine, POLICY)


def _resolve_in_subprocess(db_url: str, token: str) -> str:
    code = (
        "import sys\n"
        "from datetime import datetime, timezone, timedelta\n"
        "from infrastructure.database.models import create_db_engine\n"
        "from infrastructure.auth.db_session_store import database_session_manager\n"
        "from infrastructure.auth.sessions import SessionPolicy\n"
        "p = SessionPolicy(timedelta(days=7), timedelta(days=30), timedelta(minutes=5), True)\n"
        "e = create_db_engine(sys.argv[1])\n"
        "r = database_session_manager(e, p).resolve(sys.argv[2], "
        "now=datetime(2026, 11, 12, 11, 0, tzinfo=timezone.utc))\n"
        "print(r.user_id if r else 'NONE')\n"
        "e.dispose()\n"
    )
    out = subprocess.run([sys.executable, "-c", code, db_url, token], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip().splitlines()[-1]


# ── Persistence ──────────────────────────────────────────────────────────────
def test_only_token_hash_is_persisted(engine, user_ids):
    token, record = _manager(engine).create(user_ids[0], user_agent="UA", now=T0)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT * FROM user_sessions")).fetchall()
    assert len(rows) == 1
    flattened = " ".join(str(v) for v in rows[0])
    assert token not in flattened
    assert hash_token(token) in flattened


def test_session_survives_application_restart(make_engine, user_ids, engine):
    token, _ = _manager(engine).create(user_ids[0], now=T0)
    engine.dispose()  # every pooled connection is gone, as after a restart
    restarted = make_engine()
    init_db(restarted)  # startup path runs again
    resolved = _manager(restarted).resolve(token, now=T0 + timedelta(hours=1))
    assert resolved is not None and resolved.user_id == user_ids[0]


def test_timestamps_round_trip_as_utc(engine, user_ids):
    token, record = _manager(engine).create(user_ids[0], now=T0)
    stored = DatabaseSessionStore(engine).get(record.token_hash)
    assert stored.created_at == T0 and stored.created_at.tzinfo is not None
    assert stored.expires_at == T0 + timedelta(days=7)


# ── Multiple workers ─────────────────────────────────────────────────────────
def test_two_workers_share_sessions(make_engine, engine, user_ids):
    worker_a, worker_b = _manager(engine), _manager(make_engine())
    token, _ = worker_a.create(user_ids[0], now=T0)
    assert worker_b.resolve(token, now=T0 + timedelta(minutes=1)).user_id == user_ids[0]


def test_logout_on_one_worker_is_seen_by_all(make_engine, engine, user_ids):
    worker_a, worker_b = _manager(engine), _manager(make_engine())
    token, _ = worker_a.create(user_ids[0], now=T0)
    assert worker_b.resolve(token, now=T0) is not None
    assert worker_b.revoke(token) is True
    assert worker_a.resolve(token, now=T0) is None
    assert worker_b.resolve(token, now=T0) is None


def test_revoke_all_spans_workers_and_spares_other_users(make_engine, engine, user_ids):
    a, b = _manager(engine), _manager(make_engine())
    current, _ = a.create(user_ids[0], now=T0)
    other_device, _ = b.create(user_ids[0], now=T0)
    someone_else, _ = b.create(user_ids[1], now=T0)
    assert b.revoke_all(user_ids[0], except_token=current) == 1
    assert a.resolve(current, now=T0) is not None
    assert a.resolve(other_device, now=T0) is None
    assert a.resolve(someone_else, now=T0) is not None


def test_session_visible_and_revocable_across_processes(engine, user_ids):
    token, _ = _manager(engine).create(user_ids[0], now=T0)
    url = engine.url.render_as_string(hide_password=False)
    assert _resolve_in_subprocess(url, token) == user_ids[0]
    _manager(engine).revoke(token)
    assert _resolve_in_subprocess(url, token) == "NONE"


def test_subprocess_logout_is_seen_by_parent(engine, user_ids):
    token, _ = _manager(engine).create(user_ids[0], now=T0)
    url = engine.url.render_as_string(hide_password=False)
    code = (
        "import sys\n"
        "from infrastructure.database.models import create_db_engine\n"
        "from infrastructure.auth.db_session_store import database_session_manager\n"
        "e = create_db_engine(sys.argv[1])\n"
        "print(database_session_manager(e).revoke(sys.argv[2]))\n"
        "e.dispose()\n"
    )
    out = subprocess.run([sys.executable, "-c", code, url, token], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip().endswith("True"), out.stderr
    assert _manager(engine).resolve(token, now=T0) is None


# ── Expiry and maintenance ───────────────────────────────────────────────────
def test_sliding_touch_persists_across_workers(make_engine, engine, user_ids):
    a, b = _manager(engine), _manager(make_engine())
    token, record = a.create(user_ids[0], now=T0)
    later = T0 + timedelta(days=6)
    assert b.resolve(token, now=later) is not None
    stored = DatabaseSessionStore(engine).get(record.token_hash)
    assert stored.last_seen_at == later
    assert stored.expires_at == later + timedelta(days=7)
    # Idle window restarted from day 6, so day 12 is still valid on worker A.
    assert a.resolve(token, now=T0 + timedelta(days=12)) is not None


def test_expired_session_is_deleted_everywhere(make_engine, engine, user_ids):
    a, b = _manager(engine), _manager(make_engine())
    token, record = a.create(user_ids[0], now=T0)
    assert b.resolve(token, now=T0 + timedelta(days=8)) is None
    assert DatabaseSessionStore(engine).get(record.token_hash) is None


def test_purge_expired(engine, user_ids):
    m = _manager(engine)
    m.create(user_ids[0], now=T0)
    keep, _ = m.create(user_ids[0], now=T0 + timedelta(days=6))
    assert m.purge_expired(now=T0 + timedelta(days=7, minutes=1)) == 1
    assert m.resolve(keep, now=T0 + timedelta(days=7, minutes=1)) is not None


def test_password_change_revocation_pattern(engine, user_ids):
    """What stage 3 will do on password change: revoke others, reject older."""
    m = _manager(engine)
    current, current_record = m.create(user_ids[0], now=T0)
    stale, stale_record = m.create(user_ids[0], now=T0)
    changed_at = T0 + timedelta(minutes=1)
    assert m.revoke_all(user_ids[0], except_token=current) == 1
    assert m.resolve(stale, now=changed_at) is None
    assert predates(current_record, changed_at)  # caller then re-issues a session


def test_deleted_user_loses_all_sessions(engine, user_ids):
    m = _manager(engine)
    token, _ = m.create(user_ids[0], now=T0)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": user_ids[0]})
    assert m.resolve(token, now=T0) is None


def test_session_for_unknown_user_cannot_be_created(engine):
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError):
        _manager(engine).create("no-such-user", now=T0)


def test_garbage_tokens_never_hit_the_database(engine, monkeypatch):
    store = DatabaseSessionStore(engine)
    calls = []
    monkeypatch.setattr(store, "get", lambda h: calls.append(h))
    from infrastructure.auth.sessions import SessionManager

    m = SessionManager(store, POLICY)
    for bad in ["", "x", "' OR 1=1 --", "a" * 500, None]:
        assert m.resolve(bad, now=T0) is None
    assert calls == []
