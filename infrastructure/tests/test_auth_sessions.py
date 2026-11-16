"""Unit tests for infrastructure.auth.sessions."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from infrastructure.auth import sessions as s

T0 = datetime(2026, 11, 12, 10, 0, tzinfo=timezone.utc)

POLICY = s.SessionPolicy(
    idle_timeout=timedelta(days=7),
    absolute_lifetime=timedelta(days=30),
    touch_interval=timedelta(minutes=5),
    secure_cookie=True,
)


@pytest.fixture
def store() -> s.InMemorySessionStore:
    return s.InMemorySessionStore()


@pytest.fixture
def manager(store) -> s.SessionManager:
    return s.SessionManager(store, POLICY)


# ── Tokens ───────────────────────────────────────────────────────────────────
def test_token_shape_and_uniqueness():
    tokens = {s.new_token() for _ in range(200)}
    assert len(tokens) == 200
    assert all(s.is_well_formed_token(t) for t in tokens)


@pytest.mark.parametrize(
    "bad", [None, "", "short", "a" * 42, "a" * 44, "a" * 42 + "!", "a" * 42 + "\n", 12345]
)
def test_malformed_tokens_rejected(bad):
    assert not s.is_well_formed_token(bad)


# ── Create / resolve ─────────────────────────────────────────────────────────
def test_only_hash_is_stored(manager, store):
    token, record = manager.create("user-1", now=T0)
    assert record.token_hash == s.hash_token(token)
    assert store.get(record.token_hash) is not None
    assert store.get(token) is None
    stored_values = [str(v) for v in vars(store)["_records"][record.token_hash].__dict__.values()]
    assert token not in " ".join(stored_values)


def test_resolve_valid_session(manager):
    token, _ = manager.create("user-1", user_agent="UA", now=T0)
    resolved = manager.resolve(token, now=T0 + timedelta(minutes=1))
    assert resolved is not None and resolved.user_id == "user-1"
    assert resolved.user_agent == "UA"


def test_unknown_or_malformed_token_resolves_none(manager):
    manager.create("user-1", now=T0)
    assert manager.resolve(s.new_token(), now=T0) is None
    assert manager.resolve("not-a-token", now=T0) is None
    assert manager.resolve(None, now=T0) is None


def test_create_requires_user(manager):
    with pytest.raises(ValueError):
        manager.create("", now=T0)


def test_user_agent_is_truncated(manager):
    _, record = manager.create("u", user_agent="x" * 5000, now=T0)
    assert len(record.user_agent) == 256


# ── Expiry ───────────────────────────────────────────────────────────────────
def test_idle_timeout_expires_and_deletes(manager, store):
    token, record = manager.create("u", now=T0)
    assert manager.resolve(token, now=T0 + timedelta(days=7, seconds=-1)) is not None
    # The resolve above touched last_seen, so idle restarts from there.
    late = T0 + timedelta(days=7, seconds=-1) + timedelta(days=7)
    assert manager.resolve(token, now=late) is None
    assert store.get(record.token_hash) is None


def test_activity_slides_idle_but_not_absolute(manager):
    token, _ = manager.create("u", now=T0)
    moment = T0
    for _ in range(4):  # active every 6 days (to day 24) -> idle never trips
        moment += timedelta(days=6)
        assert manager.resolve(token, now=moment) is not None
    assert manager.resolve(token, now=T0 + timedelta(days=29, hours=23)) is not None
    # Day 30 is the hard ceiling regardless of activity.
    assert manager.resolve(token, now=T0 + timedelta(days=30)) is None


def test_touch_is_throttled(manager, store):
    token, record = manager.create("u", now=T0)
    manager.resolve(token, now=T0 + timedelta(minutes=2))
    assert store.get(record.token_hash).last_seen_at == T0
    manager.resolve(token, now=T0 + timedelta(minutes=6))
    assert store.get(record.token_hash).last_seen_at == T0 + timedelta(minutes=6)


def test_naive_datetimes_from_sqlite_are_treated_as_utc(manager, store):
    token, record = manager.create("u", now=T0)
    naive = s.SessionRecord(
        token_hash=record.token_hash, user_id="u",
        created_at=T0.replace(tzinfo=None), last_seen_at=T0.replace(tzinfo=None),
        expires_at=(T0 + timedelta(days=7)).replace(tzinfo=None),
    )
    store.add(naive)
    assert manager.resolve(token, now=T0 + timedelta(hours=1)) is not None
    assert manager.resolve(token, now=T0 + timedelta(days=8)) is None


def test_stored_expiry_cannot_extend_policy(manager, store):
    """A tampered/legacy expires_at far in the future is capped by policy."""
    token, record = manager.create("u", now=T0)
    store.add(s.SessionRecord(
        token_hash=record.token_hash, user_id="u", created_at=T0,
        last_seen_at=T0, expires_at=T0 + timedelta(days=3650),
    ))
    assert manager.resolve(token, now=T0 + timedelta(days=8)) is None


def test_future_dated_session_rejected(manager, store):
    token, record = manager.create("u", now=T0 + timedelta(hours=1))
    assert manager.resolve(token, now=T0) is None
    assert store.get(record.token_hash) is None


def test_purge_expired(manager, store):
    manager.create("u", now=T0)
    keep, _ = manager.create("u", now=T0 + timedelta(days=6))
    assert manager.purge_expired(now=T0 + timedelta(days=7, minutes=1)) == 1
    assert manager.resolve(keep, now=T0 + timedelta(days=7, minutes=1)) is not None


# ── Revocation ───────────────────────────────────────────────────────────────
def test_logout_revokes_immediately(manager):
    token, _ = manager.create("u", now=T0)
    assert manager.revoke(token) is True
    assert manager.resolve(token, now=T0) is None
    assert manager.revoke(token) is False
    assert manager.revoke("garbage") is False


def test_revoke_all_keeps_current_and_spares_other_users(manager):
    current, _ = manager.create("u", now=T0)
    other_device, _ = manager.create("u", now=T0)
    someone_else, _ = manager.create("v", now=T0)
    assert manager.revoke_all("u", except_token=current) == 1
    assert manager.resolve(current, now=T0) is not None
    assert manager.resolve(other_device, now=T0) is None
    assert manager.resolve(someone_else, now=T0) is not None


def test_revoke_all_without_exception(manager):
    a, _ = manager.create("u", now=T0)
    b, _ = manager.create("u", now=T0)
    assert manager.revoke_all("u") == 2
    assert manager.resolve(a, now=T0) is None and manager.resolve(b, now=T0) is None


def test_predates_password_change(manager):
    _, record = manager.create("u", now=T0)
    assert s.predates(record, T0 + timedelta(seconds=1))
    assert not s.predates(record, T0 - timedelta(seconds=1))
    assert not s.predates(record, None)
    assert s.predates(record, (T0 + timedelta(minutes=1)).replace(tzinfo=None))


# ── Cookie policy ────────────────────────────────────────────────────────────
def test_secure_cookie_attributes():
    kwargs = POLICY.cookie_kwargs()
    assert kwargs["key"] == "__Host-reeliq_session"
    assert kwargs["httponly"] is True
    assert kwargs["secure"] is True
    assert kwargs["samesite"] == "lax"
    assert kwargs["path"] == "/"
    assert "domain" not in kwargs  # required for the __Host- prefix
    assert kwargs["max_age"] == 30 * 24 * 3600
    delete = POLICY.delete_cookie_kwargs()
    assert delete["key"] == kwargs["key"] and delete["path"] == "/"


def _config(**overrides):
    base = dict(
        SESSION_IDLE_HOURS=168, SESSION_ABSOLUTE_HOURS=720,
        SESSION_TOUCH_INTERVAL_SECONDS=300, SESSION_COOKIE_SECURE_OVERRIDE="",
        APP_ENV="production",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    "env, override, expected",
    [
        ("production", "", True),
        ("staging", "", True),
        ("anything-unknown", "", True),   # fail secure
        ("development", "", False),
        ("test", "", False),
        ("development", "true", True),
        ("production", "false", True),    # production can never be insecure
        ("prod", "0", True),
        ("staging", "false", False),      # explicit operator choice off-prod
    ],
)
def test_secure_flag_resolution(env, override, expected):
    policy = s.policy_from_config(_config(APP_ENV=env, SESSION_COOKIE_SECURE_OVERRIDE=override))
    assert policy.secure_cookie is expected
    assert policy.cookie_name == (
        "__Host-reeliq_session" if expected else "reeliq_session"
    )


def test_idle_never_exceeds_absolute():
    policy = s.policy_from_config(_config(SESSION_IDLE_HOURS=10_000, SESSION_ABSOLUTE_HOURS=24))
    assert policy.idle_timeout == policy.absolute_lifetime == timedelta(hours=24)


def test_nonsense_config_is_clamped():
    policy = s.policy_from_config(_config(SESSION_IDLE_HOURS=0, SESSION_ABSOLUTE_HOURS=-5,
                                          SESSION_TOUCH_INTERVAL_SECONDS=-1))
    assert policy.absolute_lifetime == timedelta(hours=1)
    assert policy.touch_interval == timedelta(0)
