"""B2 stage 5: GET /api/v1/me/usage."""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from api.app import create_app
from infrastructure.database.repository import default_repository

from .conftest import WEB_HEADERS, register

USAGE = "/api/v1/me/usage"
KINDS = {"job_completed": "job", "source_seconds_processed": "second",
         "clip_rendered": "clip", "upload_bytes": "byte"}


def _completed_job(owner_id, duration=60.0):
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "youtube", owner_id=owner_id)
    default_repository.update_job(vid, status="rendering", duration_seconds=duration)
    default_repository.update_job_status(vid, "completed", guard_cancelled=True)
    return vid


def test_unauthenticated_request_is_401(anon_client):
    assert anon_client.get(USAGE).status_code == 401


def test_new_account_has_stable_zeroed_schema(client):
    response = client.get(USAGE)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"plan", "period", "current_period", "all_time", "generated_at", "notes"}
    assert body["plan"] == {"key": "free", "name": "Free", "limits_enforced": False,
                            "limits_confirmed": False}
    assert body["period"]["type"] == "calendar_month" and body["period"]["timezone"] == "UTC"
    for section in ("current_period", "all_time"):
        assert body[section] == {k: {"quantity": 0.0, "unit": u, "event_count": 0}
                                 for k, u in KINDS.items()}
    assert any("not enforced" in note for note in body["notes"])
    assert "email" not in response.text and client.user["id"] not in response.text


def test_upload_and_completion_show_up(client):
    upload = client.post("/api/v1/jobs/upload",
                         files={"file": ("u.mp4", b"\x00" * 4096, "video/mp4")})
    assert upload.status_code == 201
    _completed_job(client.user["id"], duration=42.0)
    body = client.get(USAGE).json()
    for section in ("current_period", "all_time"):
        assert body[section]["upload_bytes"] == {"quantity": 4096.0, "unit": "byte", "event_count": 1}
        assert body[section]["job_completed"]["quantity"] == 1.0
        assert body[section]["source_seconds_processed"]["quantity"] == 42.0


def test_users_only_ever_see_their_own_usage(client, app):
    other = TestClient(app, headers=WEB_HEADERS)
    other.user = register(other)
    _completed_job(other.user["id"], duration=500.0)
    _completed_job(client.user["id"], duration=10.0)
    mine = client.get(USAGE).json()["all_time"]
    assert mine["source_seconds_processed"]["quantity"] == 10.0
    # No parameter can redirect the lookup to another account.
    for params in ({"user_id": other.user["id"]}, {"owner_id": other.user["id"]},
                   {"email": other.user["email"]}):
        assert client.get(USAGE, params=params).json()["all_time"] == mine
    assert client.get(f"{USAGE}/{other.user['id']}").status_code == 404


def test_legacy_projects_are_attributed_to_nobody(client):
    _completed_job(None, duration=300.0)
    assert client.get(USAGE).json()["all_time"]["job_completed"]["event_count"] == 0


def test_usage_survives_app_restart(client):
    _completed_job(client.user["id"])
    name = client.app.state.auth.sessions.policy.cookie_name
    restarted = TestClient(create_app(), headers=WEB_HEADERS)
    restarted.cookies.set(name, client.cookies.get(name))
    assert restarted.get(USAGE).json()["all_time"]["job_completed"]["event_count"] == 1
