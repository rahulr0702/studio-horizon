"""B2 stage 3: authentication API, CSRF, CORS, cookies, metrics access."""

from __future__ import annotations

import asyncio
import threading
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.app import create_app
from api.services import auth_service as auth_module
from infrastructure.auth import passwords
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository

from .conftest import TEST_PASSWORD, WEB_HEADERS, make_admin, register, unique_email

AUTH = "/api/v1/auth"


def _client(**kwargs) -> TestClient:
    return TestClient(create_app(), headers=WEB_HEADERS, **kwargs)


def _login(client, email, password=TEST_PASSWORD):
    return client.post(f"{AUTH}/login", json={"email": email, "password": password})


def _user_row(user_id):
    with default_repository.engine.connect() as conn:
        return conn.execute(text(
            "SELECT plan, is_admin, failed_login_count, locked_until FROM users WHERE id=:u"),
            {"u": user_id}).one()


# ── Registration ─────────────────────────────────────────────────────────────
def test_register_creates_free_non_admin_account_and_signs_in(client):
    email = unique_email()
    response = client.post(f"{AUTH}/register", json={
        "email": email.upper(), "password": TEST_PASSWORD,
        "display_name": "Asha", "accept_terms": True})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["email"] == email and body["plan"] == "free" and body["is_admin"] is False
    assert "password" not in response.text and "scrypt" not in response.text
    assert client.get(f"{AUTH}/me").json()["id"] == body["id"]
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("field, value", [
    ("is_admin", True), ("plan", "pro"), ("role", "admin"), ("is_active", True),
    ("failed_login_count", -100), ("id", "chosen-id"), ("password_hash", "scrypt$x"),
])
def test_register_rejects_privileged_or_unknown_fields(client, field, value):
    response = client.post(f"{AUTH}/register", json={
        "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True, field: value})
    assert response.status_code == 422
    with default_repository.engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM users WHERE is_admin")).scalar() == 0


def test_register_requires_terms(client):
    for accept in (False, None):
        body = {"email": unique_email(), "password": TEST_PASSWORD}
        if accept is not None:
            body["accept_terms"] = accept
        assert client.post(f"{AUTH}/register", json=body).status_code == 422


def test_register_validates_password_and_email(client):
    weak = client.post(f"{AUTH}/register", json={
        "email": unique_email(), "password": "password123", "accept_terms": True})
    assert weak.status_code == 422 and "too common" in weak.text
    bad = client.post(f"{AUTH}/register", json={
        "email": "not-an-email", "password": TEST_PASSWORD, "accept_terms": True})
    assert bad.status_code == 422


def test_duplicate_email_conflicts_case_insensitively(client):
    email = unique_email()
    register(client, email)
    again = TestClient(client.app, headers=WEB_HEADERS).post(f"{AUTH}/register", json={
        "email": email.upper(), "password": TEST_PASSWORD, "accept_terms": True})
    assert again.status_code == 409


def test_registration_can_be_closed(monkeypatch):
    monkeypatch.setattr(cfg, "REGISTRATION_OPEN", False)
    response = _client().post(f"{AUTH}/register", json={
        "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True})
    assert response.status_code == 403


def test_registration_is_rate_limited_per_ip(monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_REGISTER_LIMIT_PER_IP", 2)
    c = _client()
    codes = [c.post(f"{AUTH}/register", json={
        "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True}).status_code
        for _ in range(3)]
    assert codes == [201, 201, 429]


# ── Login ────────────────────────────────────────────────────────────────────
def test_login_and_me(client):
    email = unique_email()
    register(client, email)
    fresh = _client()
    assert fresh.get(f"{AUTH}/me").status_code == 401
    response = _login(fresh, f"  {email.upper()} ")
    assert response.status_code == 200 and response.json()["email"] == email
    assert fresh.get(f"{AUTH}/me").status_code == 200


def test_wrong_password_and_unknown_email_are_indistinguishable(client):
    email = unique_email()
    register(client, email)
    wrong = _login(_client(), email, "wrong password entirely")
    unknown = _login(_client(), unique_email(), "wrong password entirely")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_unknown_email_still_spends_hashing_work(client, monkeypatch):
    calls = []
    monkeypatch.setattr(passwords, "dummy_verify", lambda: calls.append(1))
    assert _login(client, unique_email(), "whatever password").status_code == 401
    assert calls == [1]


def test_account_locks_after_threshold_and_lock_is_shared(monkeypatch):
    monkeypatch.setattr(cfg, "ACCOUNT_LOCKOUT_THRESHOLD", 3)
    monkeypatch.setattr(cfg, "AUTH_LOGIN_LIMIT_PER_EMAIL", 100)
    monkeypatch.setattr(cfg, "AUTH_LOGIN_LIMIT_PER_IP", 100)
    c = _client()
    user = register(c, unique_email())
    codes = [_login(c, user["email"], "bad password guess").status_code for _ in range(3)]
    assert codes == [401, 401, 401]
    assert _user_row(user["id"]).locked_until is not None

    locked = _login(c, user["email"])  # even the right password
    assert locked.status_code == 429 and int(locked.headers["retry-after"]) > 0
    # A different API process (fresh limiters) sees the same database lock.
    assert _login(_client(), user["email"]).status_code == 429


def test_lock_expires_and_success_resets_failures(monkeypatch):
    monkeypatch.setattr(cfg, "ACCOUNT_LOCKOUT_THRESHOLD", 3)
    c = _client()
    user = register(c, unique_email())
    _login(c, user["email"], "bad password guess")
    assert _user_row(user["id"]).failed_login_count == 1
    assert _login(c, user["email"]).status_code == 200
    assert _user_row(user["id"]).failed_login_count == 0

    with default_repository.engine.begin() as conn:  # simulate an expired lock
        conn.execute(text("UPDATE users SET locked_until = :t WHERE id = :u"),
                     {"t": (auth_module.utcnow() - timedelta(minutes=1)).replace(tzinfo=None),
                      "u": user["id"]})
    assert _login(_client(), user["email"]).status_code == 200


def test_rate_limit_applies_before_any_hashing(monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_LOGIN_LIMIT_PER_IP", 5)
    hashes = []
    monkeypatch.setattr(passwords, "dummy_verify", lambda: hashes.append("d"))
    monkeypatch.setattr(passwords, "verify_password", lambda *a: hashes.append("v") or False)
    c = _client()
    codes = [_login(c, unique_email(), "guess guess guess").status_code for _ in range(12)]
    assert codes[:5] == [401] * 5 and set(codes[5:]) == {429}
    assert len(hashes) == 5  # the 7 throttled requests did no hashing at all
    assert int(_login(c, unique_email()).headers["retry-after"]) >= 1


def test_per_email_limit_protects_one_account_from_many_ips(monkeypatch):
    monkeypatch.setattr(cfg, "AUTH_LOGIN_LIMIT_PER_EMAIL", 3)
    monkeypatch.setattr(cfg, "ACCOUNT_LOCKOUT_THRESHOLD", 100)
    c = _client()
    email = register(c, unique_email())["email"]
    service = c.app.state.auth

    async def attempt(ip):
        try:
            await service.login(email=email, password="bad bad bad", ip=ip,
                                user_agent=None, previous_token=None)
        except auth_module.AuthError as exc:
            return exc.status_code

    results = [asyncio.run(attempt(f"10.0.0.{i}")) for i in range(5)]
    assert results == [401, 401, 401, 429, 429]


def test_hashing_saturation_returns_503_immediately():
    c = _client()
    email = register(c, unique_email())["email"]
    gate = c.app.state.auth.gate
    held = 0
    while gate.try_acquire():
        held += 1
    try:
        assert held == gate.capacity
        response = _login(c, email)
        assert response.status_code == 503 and response.headers["retry-after"] == "2"
        reg = c.post(f"{AUTH}/register", json={
            "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True})
        assert reg.status_code == 503
    finally:
        for _ in range(held):
            gate.release()
    assert _login(c, email).status_code == 200  # capacity restored


def test_hashing_runs_on_dedicated_threads_not_the_event_loop(monkeypatch):
    seen = []
    real = passwords.verify_password

    def spy(*args):
        seen.append(threading.current_thread().name)
        return real(*args)

    monkeypatch.setattr(passwords, "verify_password", spy)
    c = _client()
    email = register(c, unique_email())["email"]
    assert _login(c, email).status_code == 200
    assert seen and all(name.startswith("reeliq-hash") for name in seen)


def test_concurrent_logins_beyond_capacity_get_503_not_unbounded_queue(monkeypatch):
    """With every slot busy in slow hashes, extra logins are refused at once."""
    release = threading.Event()
    started = threading.Semaphore(0)
    monkeypatch.setattr(passwords, "verify_password",
                        lambda *a: (started.release(), release.wait(10), True)[2])
    c = _client()
    email = register(c, unique_email())["email"]
    service = c.app.state.auth

    async def scenario():
        tasks = [asyncio.create_task(service.login(
            email=email, password=TEST_PASSWORD, ip=f"10.1.0.{i}", user_agent=None,
            previous_token=None)) for i in range(service.gate.capacity + 3)]
        await asyncio.sleep(0.3)
        busy = [t for t in tasks if t.done()]
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        return busy, results

    monkeypatch.setattr(cfg, "AUTH_LOGIN_LIMIT_PER_EMAIL", 1000)
    service.login_by_email.limit = 1000
    busy, results = asyncio.run(scenario())
    refused = [r for r in results if isinstance(r, auth_module.ServiceBusy)]
    succeeded = [r for r in results if isinstance(r, auth_module.AuthResult)]
    assert len(refused) == 3 and len(busy) == 3  # refused before any slow hash finished
    assert len(succeeded) == service.gate.capacity


# ── Sessions ─────────────────────────────────────────────────────────────────
def test_logout_revokes_session_and_old_cookie_cannot_be_replayed(user_client):
    cookie_name = user_client.app.state.auth.sessions.policy.cookie_name
    token = user_client.cookies.get(cookie_name)
    assert user_client.post(f"{AUTH}/logout").status_code == 204
    assert user_client.get(f"{AUTH}/me").status_code == 401
    replay = _client()
    replay.cookies.set(cookie_name, token)
    assert replay.get(f"{AUTH}/me").status_code == 401


def test_logout_without_session_is_harmless(anon_client):
    assert anon_client.post(f"{AUTH}/logout").status_code == 204


def test_session_survives_app_restart(user_client):
    cookie_name = user_client.app.state.auth.sessions.policy.cookie_name
    restarted = _client()
    restarted.cookies.set(cookie_name, user_client.cookies.get(cookie_name))
    assert restarted.get(f"{AUTH}/me").json()["id"] == user_client.user["id"]


def test_login_rotates_session_token(client):
    email = register(client, unique_email())["email"]
    name = client.app.state.auth.sessions.policy.cookie_name
    before = client.cookies.get(name)
    assert _login(client, email).status_code == 200
    after = client.cookies.get(name)
    assert after and after != before
    stale = _client()
    stale.cookies.set(name, before)
    assert stale.get(f"{AUTH}/me").status_code == 401  # fixation defence


def test_garbage_and_forged_cookies_are_rejected(client):
    name = client.app.state.auth.sessions.policy.cookie_name
    for value in ["x", "A" * 43, "' OR '1'='1", ""]:
        c = _client()
        c.cookies.set(name, value)
        assert c.get(f"{AUTH}/me").status_code == 401


def test_deactivated_account_loses_access(user_client):
    with default_repository.engine.begin() as conn:
        conn.execute(text("UPDATE users SET is_active = :f WHERE id = :u"),
                     {"f": False, "u": user_client.user["id"]})
    assert user_client.get(f"{AUTH}/me").status_code == 401
    assert _login(_client(), user_client.user["email"]).status_code == 401


def test_login_purges_expired_sessions(user_client):
    with default_repository.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO user_sessions (token_hash, user_id, created_at, last_seen_at, expires_at) "
            "VALUES (:h, :u, :t, :t, :t)"),
            {"h": "f" * 64, "u": user_client.user["id"],
             "t": (auth_module.utcnow() - timedelta(days=40)).replace(tzinfo=None)})
    assert _login(_client(), user_client.user["email"]).status_code == 200
    with default_repository.engine.connect() as conn:
        assert conn.execute(text(
            "SELECT COUNT(*) FROM user_sessions WHERE token_hash = :h"), {"h": "f" * 64}).scalar() == 0


def test_revoke_other_sessions(user_client):
    other = _client()
    assert _login(other, user_client.user["email"]).status_code == 200
    response = user_client.post(f"{AUTH}/sessions/revoke-others")
    assert response.status_code == 200 and response.json()["revoked"] == 1
    assert other.get(f"{AUTH}/me").status_code == 401
    assert user_client.get(f"{AUTH}/me").status_code == 200


# ── Password change ──────────────────────────────────────────────────────────
def test_password_change_invalidates_every_other_session(user_client):
    name = user_client.app.state.auth.sessions.policy.cookie_name
    other_device = _client()
    _login(other_device, user_client.user["email"])
    old_token = user_client.cookies.get(name)

    new_password = "a brand new passphrase 2026"
    response = user_client.post(f"{AUTH}/password", json={
        "current_password": TEST_PASSWORD, "new_password": new_password})
    assert response.status_code == 200, response.text

    assert user_client.get(f"{AUTH}/me").status_code == 200  # fresh cookie issued
    assert user_client.cookies.get(name) != old_token
    assert other_device.get(f"{AUTH}/me").status_code == 401
    replay = _client()
    replay.cookies.set(name, old_token)
    assert replay.get(f"{AUTH}/me").status_code == 401
    assert _login(_client(), user_client.user["email"]).status_code == 401
    assert _login(_client(), user_client.user["email"], new_password).status_code == 200


def test_password_change_with_wrong_current_password(user_client):
    response = user_client.post(f"{AUTH}/password", json={
        "current_password": "not my password", "new_password": "another good passphrase"})
    assert response.status_code == 400
    assert _user_row(user_client.user["id"]).failed_login_count == 1
    assert user_client.get(f"{AUTH}/me").status_code == 200  # still signed in


def test_password_change_policy_and_reuse(user_client):
    weak = user_client.post(f"{AUTH}/password", json={
        "current_password": TEST_PASSWORD, "new_password": "short"})
    same = user_client.post(f"{AUTH}/password", json={
        "current_password": TEST_PASSWORD, "new_password": TEST_PASSWORD})
    assert weak.status_code == 422 and same.status_code == 422


def test_password_change_requires_sign_in(anon_client):
    response = anon_client.post(f"{AUTH}/password", json={
        "current_password": "x" * 12, "new_password": "y" * 12})
    assert response.status_code == 401


def test_password_change_is_rate_limited(user_client, monkeypatch):
    user_client.app.state.auth.password_change_by_user.limit = 2
    codes = [user_client.post(f"{AUTH}/password", json={
        "current_password": "wrong wrong wrong", "new_password": "fine new passphrase"}).status_code
        for _ in range(3)]
    assert codes == [400, 400, 429]


# ── Privilege escalation ─────────────────────────────────────────────────────
def test_no_request_body_anywhere_accepts_privilege_fields(app):
    schema = app.openapi()
    components = schema.get("components", {}).get("schemas", {})
    request_refs = set()
    for path_item in schema["paths"].values():
        for operation in path_item.values():
            body = (operation.get("requestBody") or {}).get("content", {})
            for media in body.values():
                ref = media.get("schema", {}).get("$ref", "")
                if ref:
                    request_refs.add(ref.rsplit("/", 1)[-1])
    assert request_refs  # sanity: the scan found request schemas
    for name in request_refs:
        props = set(components[name].get("properties", {}))
        assert not props & {"is_admin", "plan", "role", "is_active"}, name


def test_profile_cannot_be_patched_into_admin(user_client):
    for method in ("patch", "put"):
        response = getattr(user_client, method)(f"{AUTH}/me", json={"is_admin": True})
        assert response.status_code in (404, 405)
    assert _user_row(user_client.user["id"]).is_admin in (False, 0)


# ── CSRF ─────────────────────────────────────────────────────────────────────
def test_state_changing_requests_without_client_header_are_rejected(raw_client):
    for path, body in [(f"{AUTH}/login", {"email": "a@example.com", "password": "x" * 12}),
                       (f"{AUTH}/register", {"email": unique_email(), "password": TEST_PASSWORD,
                                             "accept_terms": True}),
                       (f"{AUTH}/logout", None),
                       ("/api/v1/jobs", {"source_type": "youtube",
                                         "source_url": "https://youtu.be/dQw4w9WgXcQ"})]:
        response = raw_client.post(path, json=body)
        assert response.status_code == 403, path
        assert response.json()["error"]["code"] == "csrf_rejected"
    assert raw_client.delete("/api/v1/jobs/whatever").status_code == 403


def test_cross_origin_post_is_rejected_even_with_header(client):
    for origin in ("https://evil.example", "null", "http://testserver.evil.example"):
        response = client.post(f"{AUTH}/logout", headers={"Origin": origin})
        assert response.status_code == 403, origin
    response = client.post(f"{AUTH}/logout", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403


def test_same_origin_and_allowlisted_origins_pass(monkeypatch):
    monkeypatch.setattr(cfg, "API_CORS_ORIGINS", "https://app.reeliq.example")
    c = _client()
    assert c.post(f"{AUTH}/logout", headers={"Origin": "http://testserver"}).status_code == 204
    assert c.post(f"{AUTH}/logout",
                  headers={"Origin": "https://app.reeliq.example"}).status_code == 204


def test_safe_methods_need_no_header(raw_client):
    assert raw_client.get("/api/v1/health/live").status_code == 200
    assert raw_client.get(f"{AUTH}/me").status_code == 401  # auth, not CSRF


# ── CORS ─────────────────────────────────────────────────────────────────────
def _preflight(client, origin):
    return client.options(f"{AUTH}/login", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-reeliq-client"})


def test_cors_allows_only_listed_origins(monkeypatch):
    monkeypatch.setattr(cfg, "API_CORS_ORIGINS", "https://app.reeliq.example, *, ftp://bad")
    c = _client()
    ok = _preflight(c, "https://app.reeliq.example")
    assert ok.headers.get("access-control-allow-origin") == "https://app.reeliq.example"
    assert ok.headers.get("access-control-allow-credentials") == "true"
    evil = _preflight(c, "https://evil.example")
    assert evil.headers.get("access-control-allow-origin") is None
    simple = c.get("/api/v1/health/live", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in simple.headers


def test_wildcard_cors_is_never_honoured(monkeypatch):
    monkeypatch.setattr(cfg, "API_CORS_ORIGINS", "*")
    monkeypatch.setattr(cfg, "APP_ENV", "production")
    c = _client()
    response = _preflight(c, "https://evil.example")
    assert response.headers.get("access-control-allow-origin") not in ("*", "https://evil.example")


def test_dev_defaults_allow_only_the_vite_dev_server(monkeypatch):
    from api.security import allowed_origins

    monkeypatch.setattr(cfg, "API_CORS_ORIGINS", "")
    monkeypatch.setattr(cfg, "APP_ENV", "development")
    assert allowed_origins() == ["http://localhost:5173", "http://127.0.0.1:5173"]
    monkeypatch.setattr(cfg, "APP_ENV", "production")
    assert allowed_origins() == []


# ── Cookies ──────────────────────────────────────────────────────────────────
def test_cookie_attributes_in_development(client):
    response = client.post(f"{AUTH}/register", json={
        "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True})
    cookie = response.headers["set-cookie"]
    assert cookie.startswith("reeliq_session=")
    lowered = cookie.lower()
    assert "httponly" in lowered and "samesite=lax" in lowered and "path=/" in lowered
    assert "domain=" not in lowered


def test_cookie_is_secure_host_prefixed_in_production(monkeypatch):
    monkeypatch.setattr(cfg, "APP_ENV", "production")
    monkeypatch.setattr(cfg, "SESSION_COOKIE_SECURE_OVERRIDE", "false")  # must be ignored
    c = TestClient(create_app(), headers=WEB_HEADERS, base_url="https://testserver")
    response = c.post(f"{AUTH}/register", json={
        "email": unique_email(), "password": TEST_PASSWORD, "accept_terms": True})
    cookie = response.headers["set-cookie"].lower()
    assert cookie.startswith("__host-reeliq_session=")
    assert "; secure" in cookie and "httponly" in cookie and "samesite=lax" in cookie
    assert c.get(f"{AUTH}/me").status_code == 200
    logout = c.post(f"{AUTH}/logout").headers["set-cookie"].lower()
    assert logout.startswith("__host-reeliq_session=") and "max-age=0" in logout


# ── Metrics ──────────────────────────────────────────────────────────────────
METRICS = "/api/v1/metrics"
TOKEN = "m" * 40


def test_metrics_require_auth(anon_client, user_client):
    assert anon_client.get(METRICS).status_code == 401
    assert user_client.get(METRICS).status_code == 403


def test_metrics_for_admin_session(user_client):
    make_admin(user_client.user["id"])
    assert user_client.get(METRICS).status_code in (200, 503)  # 503: prometheus_client absent


def test_metrics_bearer_token(anon_client, monkeypatch):
    monkeypatch.setattr(cfg, "METRICS_TOKEN", TOKEN)
    assert anon_client.get(METRICS, headers={"Authorization": f"Bearer {TOKEN}"}).status_code in (200, 503)
    assert anon_client.get(METRICS, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert anon_client.get(METRICS, headers={"Authorization": f"Basic {TOKEN}"}).status_code == 401


def test_short_metrics_token_is_ignored(anon_client, monkeypatch):
    monkeypatch.setattr(cfg, "METRICS_TOKEN", "short")
    assert anon_client.get(METRICS, headers={"Authorization": "Bearer short"}).status_code == 401
