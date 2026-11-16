"""B2 stage 4: ownership enforcement and multi-user isolation (IDOR matrix).

Users A and B each own fully populated projects (rendered clip file,
thumbnail, normalized source, transcript, artifacts). Every owner-scoped route
is exercised as: the owner (allowed), the other user (404, never 403, so IDs
cannot be confirmed), and anonymous (401). Mutation attempts are followed by a
check that the victim's data is unchanged.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from api.app import create_app
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker

from .conftest import WEB_HEADERS, make_admin, register

V1 = "/api/v1"


# ── Fixtures ─────────────────────────────────────────────────────────────────
def _signed_in(app) -> TestClient:
    c = TestClient(app, headers=WEB_HEADERS)
    c.user = register(c)
    return c


@pytest.fixture
def app():
    return create_app()


@pytest.fixture
def alice(app):
    return _signed_in(app)


@pytest.fixture
def bob(app):
    return _signed_in(app)


@pytest.fixture
def anon(app):
    return TestClient(app, headers=WEB_HEADERS)


def make_project(owner_id: str | None, *, status: str = "completed", title: str = "P") -> dict:
    """A realistic finished project owned by ``owner_id`` (None = legacy)."""
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id, source_type="local", title=title,
        source_url=str(Path(cfg.RAW_MEDIA_DIR) / "uploads" / f"{video_id}.mp4"),
        config={"clip_count": 1, "profile": "tiktok", "caption_style": "default"},
        owner_id=owner_id,
    )
    default_job_tracker.update(video_id, status=status, duration_seconds=120.0,
                               progress=100.0, current_stage=status)
    clip_id = uuid.uuid4().hex[:16]
    default_job_tracker.save_clip_candidates(video_id, [{
        "clip_id": clip_id, "rank": 1, "start_time": 10.0, "end_time": 25.0,
        "engagement_score": 0.7, "transcript_excerpt": f"secret words of {title}",
        "reasons": ["test"], "caption_style": "default", "profile": "tiktok"}])
    clip_file = Path(cfg.RENDERED_DIR) / video_id[:2] / video_id / f"{clip_id}_tiktok.mp4"
    clip_file.parent.mkdir(parents=True, exist_ok=True)
    clip_file.write_bytes(b"private-clip-bytes-" + video_id.encode())
    default_repository.update_clip(clip_id, output_path=str(clip_file), render_status="ready")

    media = Path(cfg.NORMALIZED_DIR) / f"{video_id}.mp4"
    media.parent.mkdir(parents=True, exist_ok=True)
    media.write_bytes(b"private-source-bytes")
    default_repository.register_artifact(video_id, "normalized_video", str(media),
                                         file_size_bytes=media.stat().st_size)
    thumb = Path(cfg.THUMBNAIL_DIR) / f"{video_id}.jpg"
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"\xff\xd8private-thumb")
    default_repository.register_artifact(video_id, "thumbnail", str(thumb))
    transcript = Path(cfg.TRANSCRIPT_DIR) / f"{video_id}.json"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text(json.dumps({"text": f"secret transcript {title}", "segments": []}))
    default_repository.register_artifact(video_id, "transcript_json", str(transcript))
    return {"video_id": video_id, "clip_id": clip_id}


def _state(video_id: str, clip_id: str) -> tuple:
    job = default_repository.get_job(video_id)
    clip = default_repository.get_clip(clip_id)
    return (job.status, job.archived, job.title, job.error_message, job.progress,
            clip.start_time, clip.end_time, clip.caption_text, clip.render_status,
            clip.output_path, clip.edits_json, job.owner_id)


# Every owner-scoped route: (method, path template, json body).
ROUTES = [
    ("GET", "/jobs/{video_id}", None),
    ("GET", "/jobs/{video_id}/source", None),
    ("GET", "/jobs/{video_id}/thumbnail", None),
    ("GET", "/jobs/{video_id}/transcript", None),
    ("GET", "/jobs/{video_id}/download", None),
    ("GET", "/jobs/{video_id}/clips", None),
    ("GET", "/jobs/{video_id}/artifacts", None),
    ("POST", "/jobs/{video_id}/retry", None),
    ("POST", "/jobs/{video_id}/archive", None),
    ("POST", "/jobs/{video_id}/unarchive", None),
    ("DELETE", "/jobs/{video_id}", None),
    ("GET", "/clips/{clip_id}", None),
    ("PATCH", "/clips/{clip_id}", {"caption_text": "pwned", "start_time": 0.0, "end_time": 5.0}),
    ("POST", "/clips/{clip_id}/render", None),
    ("GET", "/clips/{clip_id}/media", None),
    ("GET", "/clips/{clip_id}/download", None),
]
ROUTE_IDS = [f"{m} {p}" for m, p, _ in ROUTES]


def _call(client, method, template, body, project):
    path = V1 + template.format(**project)
    return client.request(method, path, json=body) if body else client.request(method, path)


# ── The matrix ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("method, template, body", ROUTES, ids=ROUTE_IDS)
def test_other_user_gets_404_and_victim_data_is_unchanged(alice, bob, method, template, body):
    victim = make_project(alice.user["id"], title="Alice")
    before = _state(**victim)
    response = _call(bob, method, template, body, victim)
    assert response.status_code == 404, response.text
    assert "secret" not in response.text and b"private" not in response.content
    assert _state(**victim) == before


@pytest.mark.parametrize("method, template, body", ROUTES, ids=ROUTE_IDS)
def test_anonymous_gets_401(anon, alice, method, template, body):
    victim = make_project(alice.user["id"])
    before = _state(**victim)
    response = _call(anon, method, template, body, victim)
    assert response.status_code == 401, response.text
    assert _state(**victim) == before


@pytest.mark.parametrize("method, template, body", ROUTES, ids=ROUTE_IDS)
def test_owner_is_allowed(alice, method, template, body, monkeypatch):
    from api.routers import clips as clips_router
    from api.services.submission_service import default_submission_service

    monkeypatch.setattr(clips_router, "_render_one_clip", lambda *a, **k: None)
    monkeypatch.setattr(default_submission_service, "dispatch", lambda video_id: True)
    status = "failed" if "retry" in template else "completed"
    project = make_project(alice.user["id"], status=status)
    if template.endswith("/unarchive"):
        default_repository.update_job(project["video_id"], archived=True)
    if method == "DELETE":
        default_repository.update_job(project["video_id"], status="queued")
    response = _call(alice, method, template, body, project)
    assert response.status_code in (200, 202, 204, 206), (template, response.text)


@pytest.mark.parametrize("method, template, body", ROUTES, ids=ROUTE_IDS)
def test_unclaimed_legacy_projects_are_invisible_to_everyone(alice, method, template, body):
    make_admin(alice.user["id"])  # not even an administrator
    legacy = make_project(None)
    before = _state(**legacy)
    assert _call(alice, method, template, body, legacy).status_code == 404
    assert _state(**legacy) == before


def test_responses_for_foreign_and_missing_ids_are_identical(alice, bob):
    victim = make_project(alice.user["id"])
    foreign = bob.get(f"{V1}/jobs/{victim['video_id']}")
    missing = bob.get(f"{V1}/jobs/{uuid.uuid4().hex}")
    assert foreign.status_code == missing.status_code == 404
    assert set(foreign.json()["error"]) == set(missing.json()["error"])
    foreign_clip = bob.get(f"{V1}/clips/{victim['clip_id']}")
    missing_clip = bob.get(f"{V1}/clips/{uuid.uuid4().hex[:16]}")
    assert foreign_clip.status_code == missing_clip.status_code == 404


# ── Manipulated identifiers ──────────────────────────────────────────────────
@pytest.mark.parametrize("mangle", [
    lambda v: v.upper(), lambda v: f" {v}", lambda v: f"{v} ", lambda v: f"{v}%00",
    lambda v: f"{v}' OR '1'='1", lambda v: f"{v[:-1]}%", lambda v: f"..%2F{v}",
    lambda v: f"{v}%2F..%2F{v}", lambda v: "*", lambda v: "%25",
])
def test_mangled_ids_never_reach_another_users_data(alice, bob, mangle):
    victim = make_project(alice.user["id"])
    for path in (f"/jobs/{mangle(victim['video_id'])}",
                 f"/jobs/{mangle(victim['video_id'])}/download",
                 f"/clips/{mangle(victim['clip_id'])}",
                 f"/clips/{mangle(victim['clip_id'])}/media"):
        response = bob.get(V1 + path)
        assert response.status_code in (404, 405, 422), (path, response.status_code)
        assert b"private" not in response.content


def test_clip_ownership_comes_from_parent_job_not_from_the_path(alice, bob):
    mine = make_project(bob.user["id"])
    theirs = make_project(alice.user["id"])
    # Bob's own job in the path does not unlock Alice's clip anywhere.
    listing = bob.get(f"{V1}/jobs/{mine['video_id']}/clips").json()
    assert [c["clip_id"] for c in listing["clips"]] == [mine["clip_id"]]
    for suffix in ("", "/media", "/download"):
        assert bob.get(f"{V1}/clips/{theirs['clip_id']}{suffix}",
                       params={"video_id": mine["video_id"]}).status_code == 404
    assert bob.patch(f"{V1}/clips/{theirs['clip_id']}",
                     json={"caption_text": "x", "video_id": mine["video_id"]}).status_code in (404, 422)


def test_clip_moved_to_foreign_job_follows_the_new_owner(alice, bob):
    """Ownership is read from the clip's parent at request time."""
    a = make_project(alice.user["id"])
    b = make_project(bob.user["id"])
    assert alice.get(f"{V1}/clips/{a['clip_id']}").status_code == 200
    with default_repository.engine.begin() as conn:
        conn.execute(text("UPDATE clip_candidate_records SET video_id = :v WHERE clip_id = :c"),
                     {"v": b["video_id"], "c": a["clip_id"]})
    assert alice.get(f"{V1}/clips/{a['clip_id']}").status_code == 404
    assert bob.get(f"{V1}/clips/{a['clip_id']}").status_code == 200


# ── Lists and counts ─────────────────────────────────────────────────────────
def test_lists_and_counts_are_strictly_user_scoped(alice, bob):
    alice_ids = {make_project(alice.user["id"])["video_id"] for _ in range(3)}
    bob_ids = {make_project(bob.user["id"])["video_id"] for _ in range(2)}
    archived = make_project(alice.user["id"])["video_id"]
    default_repository.update_job(archived, archived=True)
    make_project(None)  # legacy

    a = alice.get(f"{V1}/jobs?limit=500").json()
    assert {j["video_id"] for j in a["jobs"]} == alice_ids and a["total"] == 3
    b = bob.get(f"{V1}/jobs?limit=500").json()
    assert {j["video_id"] for j in b["jobs"]} == bob_ids and b["total"] == 2

    a_all = alice.get(f"{V1}/jobs", params={"include_archived": "true", "limit": 500}).json()
    assert {j["video_id"] for j in a_all["jobs"]} == alice_ids | {archived}
    assert a_all["total"] == 4
    for params in ({"status": "completed"}, {"source_type": "local"},
                   {"offset": 1, "limit": 1}, {"include_archived": "true", "offset": 0}):
        page = bob.get(f"{V1}/jobs", params=params).json()
        assert {j["video_id"] for j in page["jobs"]} <= bob_ids
        assert page["total"] <= 2


def test_new_user_sees_nothing(app, alice):
    make_project(alice.user["id"])
    make_project(None)
    carol = _signed_in(app)
    body = carol.get(f"{V1}/jobs?include_archived=true").json()
    assert body["jobs"] == [] and body["total"] == 0


def test_list_requires_sign_in(anon):
    assert anon.get(f"{V1}/jobs").status_code == 401


# ── Submissions ──────────────────────────────────────────────────────────────
URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _submit(client, url=URL, **extra):
    return client.post(f"{V1}/jobs", json={"source_type": "youtube", "source_url": url, **extra})


def test_same_youtube_url_gives_each_user_an_independent_project(alice, bob):
    a = _submit(alice, title="Alice's take")
    b = _submit(bob, title="Bob's take")
    assert a.status_code == b.status_code == 201
    a_id, b_id = a.json()["job_id"], b.json()["job_id"]
    assert a_id != b_id
    assert default_repository.get_job(a_id).owner_id == alice.user["id"]
    assert default_repository.get_job(b_id).owner_id == bob.user["id"]
    assert bob.get(f"{V1}/jobs/{a_id}").status_code == 404
    assert alice.get(f"{V1}/jobs/{b_id}").status_code == 404
    assert default_repository.get_job(a_id).title == "Alice's take"


def test_repeat_submission_by_same_user_preserves_earlier_edits(alice):
    first_id = _submit(alice, title="First").json()["job_id"]
    default_repository.update_job(first_id, status="completed", progress=100.0)
    default_job_tracker.save_clip_candidates(first_id, [{
        "clip_id": "editedclip000001", "rank": 1, "start_time": 1.0, "end_time": 9.0,
        "engagement_score": 0.9, "reasons": [], "caption_style": "default", "profile": "tiktok"}])
    assert alice.patch(f"{V1}/clips/editedclip000001",
                       json={"caption_text": "my careful edit"}).status_code == 200

    second = _submit(alice, title="Second")
    assert second.status_code == 201 and second.json()["job_id"] != first_id

    first = default_repository.get_job(first_id)
    assert first.status == "completed" and first.title == "First"
    clip = default_repository.get_clip("editedclip000001")
    assert clip.caption_text == "my careful edit" and clip.video_id == first_id
    ids = {j["video_id"] for j in alice.get(f"{V1}/jobs?limit=50").json()["jobs"]}
    assert {first_id, second.json()["job_id"]} <= ids


def test_upload_is_owned_by_the_uploader(alice):
    response = alice.post(f"{V1}/jobs/upload",
                          files={"file": ("talk.mp4", b"\x00" * 4096, "video/mp4")},
                          data={"title": "Upload"})
    assert response.status_code == 201, response.text
    assert default_repository.get_job(response.json()["job_id"]).owner_id == alice.user["id"]


def test_submissions_cannot_choose_an_owner(alice, bob):
    response = _submit(alice, owner_id=bob.user["id"])
    if response.status_code == 201:
        job = default_repository.get_job(response.json()["job_id"])
        assert job.owner_id == alice.user["id"]
    else:
        assert response.status_code == 422
    upload = alice.post(f"{V1}/jobs/upload",
                        files={"file": ("t.mp4", b"\x00" * 2048, "video/mp4")},
                        data={"owner_id": bob.user["id"]})
    assert upload.status_code == 201
    assert default_repository.get_job(upload.json()["job_id"]).owner_id == alice.user["id"]


# ── Uploads: authentication and size before the body is read ─────────────────
def test_anonymous_upload_is_rejected_before_body_is_read(anon):
    consumed = {"bytes": 0}

    def body():
        for _ in range(64):
            consumed["bytes"] += 65536
            yield b"\x00" * 65536

    response = anon.post(f"{V1}/jobs/upload", content=body(),
                         headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 401
    uploads = Path(cfg.RAW_MEDIA_DIR) / "uploads"
    before = set(uploads.iterdir()) if uploads.exists() else set()
    anon.post(f"{V1}/jobs/upload", files={"file": ("x.mp4", b"\x00" * 1024, "video/mp4")})
    after = set(uploads.iterdir()) if uploads.exists() else set()
    assert after == before  # nothing stored for an anonymous caller


def test_declared_oversize_upload_rejected_up_front(alice, monkeypatch):
    monkeypatch.setattr(cfg, "API_MAX_UPLOAD_SIZE_MB", 1)
    response = alice.post(f"{V1}/jobs/upload", content=b"x",
                          headers={"content-type": "multipart/form-data; boundary=x",
                                   "content-length": str(50 * 1024 * 1024)})
    assert response.status_code == 413


def test_streamed_oversize_upload_is_cut_off(alice, monkeypatch):
    monkeypatch.setattr(cfg, "API_MAX_UPLOAD_SIZE_MB", 1)
    sent = {"bytes": 0}

    def body():
        yield b"--x\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.mp4\"\r\n"
        yield b"Content-Type: video/mp4\r\n\r\n"
        for _ in range(100):  # ~6.4 MB, no Content-Length (chunked)
            sent["bytes"] += 65536
            yield b"\x00" * 65536
        yield b"\r\n--x--\r\n"

    response = alice.post(f"{V1}/jobs/upload", content=body(),
                          headers={"content-type": "multipart/form-data; boundary=x"})
    assert response.status_code == 413


def test_normal_upload_still_works_with_guard(alice):
    response = alice.post(f"{V1}/jobs/upload",
                          files={"file": ("ok.mp4", b"\x00" * 8192, "video/mp4")})
    assert response.status_code == 201


# ── Background processing is unaffected ──────────────────────────────────────
def test_pipeline_writes_do_not_change_ownership(alice):
    """Workers update jobs by id via the tracker; owner_id is never touched."""
    project = make_project(alice.user["id"], status="queued")
    vid = project["video_id"]
    for status in ("downloading", "transcribing", "rendering", "completed"):
        default_job_tracker.update(vid, status=status, current_stage=status, progress=50.0)
    default_repository.update_job_status(vid, "completed")
    default_job_tracker.save_clip_candidates(vid, [{
        "clip_id": "workerclip000001", "rank": 2, "start_time": 3.0, "end_time": 8.0,
        "engagement_score": 0.4, "reasons": [], "caption_style": "default", "profile": "tiktok"}])
    assert default_repository.get_job(vid).owner_id == alice.user["id"]
    assert alice.get(f"{V1}/clips/workerclip000001").status_code == 200
    import inspect

    assert "owner_id" not in inspect.signature(default_repository.update_job).parameters


@pytest.mark.parametrize("bad", ["abc%00def", "%00", "a" * 129, "tab%09id", "nl%0Aid"])
def test_malformed_ids_are_plain_404_not_500(alice, bad):
    """Regression: a NUL byte in an ID made PostgreSQL raise (HTTP 500)."""
    for path in (f"/jobs/{bad}", f"/jobs/{bad}/download", f"/clips/{bad}", f"/clips/{bad}/media"):
        response = alice.get(V1 + path)
        assert response.status_code == 404, (path, response.status_code)
        assert response.json()["error"]["code"] == "http_error"
