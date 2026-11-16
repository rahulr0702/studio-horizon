"""Product-level API tests for the ReelIQ workflow.

These tests cover the endpoints the React product depends on: real uploads,
clip editing, range streaming, ZIP export, retry/cancel, and security headers.
They run against the isolated test database created by the repository conftest.
"""

from __future__ import annotations

import io
import json
import uuid
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker


# Projects created by helpers belong to the signed-in test client's user.
_OWNER: dict[str, str | None] = {"id": None}


@pytest.fixture(autouse=True)
def _owned_by_client(client):
    _OWNER["id"] = client.user["id"]
    yield
    _OWNER["id"] = None


def _new_job(
    *,
    status: str = "completed",
    duration: float = 120.0,
    title: str = "Test project",
) -> str:
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="local",
        source_url=str(Path(cfg.RAW_MEDIA_DIR) / "uploads" / "source.mp4"),
        title=title,
        config={"clip_count": 2, "profile": "tiktok", "caption_style": "default"},
        owner_id=_OWNER["id"],
    )
    default_job_tracker.update(
        video_id,
        status=status,
        duration_seconds=duration,
        progress=100.0,
        current_stage=status,
    )
    return video_id


def _new_clip(
    video_id: str,
    *,
    clip_id: str | None = None,
    start: float = 10.0,
    end: float = 25.0,
    output: bytes | None = b"fake-mp4-bytes",
) -> tuple[str, Path | None]:
    clip_id = clip_id or uuid.uuid4().hex[:16]
    default_job_tracker.save_clip_candidates(
        video_id,
        [
            {
                "clip_id": clip_id,
                "rank": 1,
                "start_time": start,
                "end_time": end,
                "engagement_score": 0.5,
                "transcript_excerpt": "A useful moment from the transcript.",
                "reasons": ["test"],
                "caption_style": "default",
                "profile": "tiktok",
            }
        ],
    )
    output_path = None
    if output is not None:
        output_path = (
            Path(cfg.RENDERED_DIR) / video_id[:2] / video_id / f"{clip_id}_tiktok.mp4"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(output)
        default_repository.update_clip(
            clip_id,
            output_path=str(output_path),
            render_status="ready",
        )
    return clip_id, output_path


def test_upload_persists_user_title_and_unique_projects(
    client: TestClient, monkeypatch
):
    from api.services.submission_service import default_submission_service

    monkeypatch.setattr(
        default_submission_service, "dispatch", lambda video_id: True
    )

    payload = b"\x00" * 2048
    responses = []
    for title in ("First upload", "Second upload"):
        response = client.post(
            "/api/v1/jobs/upload",
            files={"file": ("demo.mp4", payload, "video/mp4")},
            data={
                "title": title,
                "clip_count": "2",
                "profile": "youtube_shorts",
                "caption_style": "tiktok",
                "direction": "focus on pricing",
            },
        )
        assert response.status_code == 201, response.text
        responses.append(response.json())

    first_id = responses[0]["job_id"]
    second_id = responses[1]["job_id"]
    assert first_id != second_id

    first = default_repository.get_job(first_id)
    assert first is not None
    assert first.title == "First upload"
    assert first.source_type == "local"
    config = json.loads(first.config_json)
    assert config["clip_count"] == 2
    assert config["profile"] == "youtube_shorts"
    assert config["caption_style"] == "tiktok"
    assert config["direction"] == "focus on pricing"


def test_upload_persists_supported_maximum_clip_count(
    client: TestClient, monkeypatch
):
    from api.services.submission_service import default_submission_service

    monkeypatch.setattr(
        default_submission_service, "dispatch", lambda video_id: True
    )
    response = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("demo.mp4", b"\x00" * 2048, "video/mp4")},
        data={
            "title": "Ten clip request",
            "clip_count": str(cfg.MAX_CLIP_COUNT),
            "profile": "tiktok",
            "caption_style": "tiktok",
        },
    )
    assert response.status_code == 201, response.text
    job = default_repository.get_job(response.json()["job_id"])
    config = json.loads(job.config_json)
    assert config["clip_count"] == cfg.MAX_CLIP_COUNT
    assert config["caption_style"] == "tiktok"


def test_clip_count_above_supported_maximum_is_rejected(client: TestClient):
    response = client.post(
        "/api/v1/jobs",
        json={
            "source_type": "local",
            "local_file_path": str(Path(cfg.RAW_MEDIA_DIR) / "missing.mp4"),
            "clip_count": cfg.MAX_CLIP_COUNT + 1,
        },
    )
    assert response.status_code == 422
    detail = json.dumps(response.json())
    assert f"1 and {cfg.MAX_CLIP_COUNT}" in detail

    upload = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("demo.mp4", b"\x00" * 2048, "video/mp4")},
        data={"clip_count": str(cfg.MAX_CLIP_COUNT + 1)},
    )
    assert upload.status_code == 422
    assert "silently reduce" in upload.text


def test_upload_rejects_unsupported_type_and_empty_file(client: TestClient):
    bad_type = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_type.status_code == 415

    bad_content = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("video.mp4", b"hello", "text/plain")},
    )
    assert bad_content.status_code == 415

    empty = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert empty.status_code == 400


def test_clip_count_explanation_is_exposed_in_config(client: TestClient):
    video_id = _new_job()
    job = default_repository.get_job(video_id)
    config = json.loads(job.config_json)
    config.update(
        {
            "clip_count_requested": 10,
            "clip_count_available": 1,
            "clip_count_note": "Only one standalone moment passed the threshold.",
        }
    )
    default_repository.update_job(video_id, config=config)

    response = client.get(f"/api/v1/jobs/{video_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["config"]["clip_count_requested"] == 10
    assert data["config"]["clip_count_available"] == 1
    assert data["config"]["clip_count_note"] == (
        "Only one standalone moment passed the threshold."
    )


def test_failed_job_exposes_failure_code_and_retry_clears_it(
    client: TestClient, monkeypatch
):
    from api.services.submission_service import default_submission_service

    video_id = _new_job(status="failed")
    job = default_repository.get_job(video_id)
    config = json.loads(job.config_json)
    config["failure_code"] = "access_denied"
    config["failure_recoverable"] = False
    default_repository.update_job(video_id, config=config)

    response = client.get(f"/api/v1/jobs/{video_id}")
    assert response.status_code == 200
    assert response.json()["error_code"] == "access_denied"
    assert response.json()["error_recoverable"] is False

    monkeypatch.setattr(
        default_submission_service, "dispatch", lambda target_id: True
    )
    retried = client.post(f"/api/v1/jobs/{video_id}/retry")
    assert retried.status_code == 200, retried.text
    refreshed = default_repository.get_job(video_id)
    refreshed_config = json.loads(refreshed.config_json)
    assert "failure_code" not in refreshed_config
    assert "failure_recoverable" not in refreshed_config


def test_clip_edit_marks_render_stale_and_clears_output(client: TestClient):
    video_id = _new_job()
    clip_id, _ = _new_clip(video_id)

    response = client.patch(
        f"/api/v1/clips/{clip_id}",
        json={
            "start_time": 12.5,
            "end_time": 24.0,
            "caption_text": "Clarity beats volume.",
            "caption_style": "tiktok",
            "subtitle_offset": -40,
            "font_size": 64,
            "crop": {"x": 0, "y": 0, "width": 720, "height": 720},
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["start_time"] == 12.5
    assert data["end_time"] == 24.0
    assert data["caption_text"] == "Clarity beats volume."
    assert data["caption_style"] == "tiktok"
    assert data["has_edits"] is True
    assert data["render_status"] == "stale"
    assert data["edits"]["subtitle_offset"] == -40
    assert data["edits"]["crop"]["width"] == 720
    assert data["media_url"] is None


def test_clip_edit_validation(client: TestClient):
    video_id = _new_job()
    clip_id, _ = _new_clip(video_id)

    bad_timing = client.patch(
        f"/api/v1/clips/{clip_id}",
        json={"start_time": 30.0, "end_time": 30.0},
    )
    assert bad_timing.status_code == 422

    bad_style = client.patch(
        f"/api/v1/clips/{clip_id}",
        json={"caption_style": "not-a-style"},
    )
    assert bad_style.status_code == 422

    bad_profile = client.patch(
        f"/api/v1/clips/{clip_id}",
        json={"profile": "not-a-profile"},
    )
    assert bad_profile.status_code == 422

    bad_crop = client.patch(
        f"/api/v1/clips/{clip_id}",
        json={"crop": {"x": 0, "y": 0, "width": 99999, "height": 99999}},
    )
    assert bad_crop.status_code == 422


def test_clip_render_endpoint_schedules_background_render(
    client: TestClient, monkeypatch
):
    video_id = _new_job()
    clip_id, _ = _new_clip(video_id)

    calls: list[tuple[str, str, str]] = []

    def fake_render(video: str, clip: str, profile: str) -> None:
        calls.append((video, clip, profile))

    monkeypatch.setattr("api.routers.clips._render_one_clip", fake_render)

    response = client.post(f"/api/v1/clips/{clip_id}/render")
    assert response.status_code == 202, response.text
    assert response.json()["render_status"] == "rendering"
    assert calls == [(video_id, clip_id, "tiktok")]

    record = default_repository.get_clip(clip_id)
    assert record is not None
    assert record.render_status == "rendering"


def test_clip_media_supports_range_requests(client: TestClient):
    video_id = _new_job()
    content = bytes(range(256)) * 16
    clip_id, _ = _new_clip(video_id, output=content)

    response = client.get(
        f"/api/v1/clips/{clip_id}/media",
        headers={"Range": "bytes=100-199"},
    )
    assert response.status_code == 206
    assert response.content == content[100:200]
    assert response.headers["content-range"] == f"bytes 100-199/{len(content)}"
    assert response.headers["accept-ranges"] == "bytes"

    invalid = client.get(
        f"/api/v1/clips/{clip_id}/media",
        headers={"Range": "bytes=999999-1000000"},
    )
    assert invalid.status_code == 416


def test_zip_export_contains_rendered_clips_and_manifest(client: TestClient):
    video_id = _new_job(title="Launch story")
    _new_clip(video_id, start=0.0, end=10.0, output=b"first-clip")
    _new_clip(video_id, start=20.0, end=35.0, output=b"second-clip")

    response = client.get(f"/api/v1/jobs/{video_id}/download")
    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = archive.namelist()
        assert len(names) == 3
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["product"] == "ReelIQ by Studio Horizon"
        assert manifest["clip_count"] == 2
        assert manifest["title"] == "Launch story"
        assert {clip["file_name"] for clip in manifest["clips"]} == {
            name for name in names if name.endswith(".mp4")
        }


def test_zip_export_requires_ready_clips(client: TestClient):
    video_id = _new_job()
    _new_clip(video_id, output=None)

    response = client.get(f"/api/v1/jobs/{video_id}/download")
    assert response.status_code == 409


def test_retry_and_cancel_flow(client: TestClient, monkeypatch):
    from api.services.submission_service import default_submission_service

    monkeypatch.setattr(
        default_submission_service, "dispatch", lambda video_id: True
    )
    video_id = _new_job(status="failed")

    retry = client.post(f"/api/v1/jobs/{video_id}/retry")
    assert retry.status_code == 200, retry.text
    assert retry.json()["status"] == "queued"

    cancelled = client.delete(f"/api/v1/jobs/{video_id}")
    assert cancelled.status_code == 204

    job = default_repository.get_job(video_id)
    assert job is not None
    assert job.status == "cancelled"

    second_retry = client.post(f"/api/v1/jobs/{video_id}/retry")
    assert second_retry.status_code == 200
    assert second_retry.json()["status"] == "queued"


def test_archive_hides_project_without_deleting_it(client: TestClient):
    video_id = _new_job(title="Archive me")

    archived = client.post(f"/api/v1/jobs/{video_id}/archive")
    assert archived.status_code == 200, archived.text
    assert archived.json()["archived"] is True

    default_list = client.get("/api/v1/jobs?limit=500").json()
    assert video_id not in {job["video_id"] for job in default_list["jobs"]}

    all_list = client.get(
        "/api/v1/jobs?limit=500&include_archived=true"
    ).json()
    assert video_id in {job["video_id"] for job in all_list["jobs"]}
    assert default_repository.get_job(video_id) is not None

    restored = client.post(f"/api/v1/jobs/{video_id}/unarchive")
    assert restored.status_code == 200
    assert restored.json()["archived"] is False


def test_active_projects_cannot_be_archived(client: TestClient):
    video_id = _new_job(status="processing")

    response = client.post(f"/api/v1/jobs/{video_id}/archive")
    assert response.status_code == 409


def test_security_headers_and_unknown_ids(client: TestClient):
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert "camera=()" in health.headers["permissions-policy"]

    assert client.get("/api/v1/clips/does-not-exist").status_code == 404
    assert client.get("/api/v1/clips/does-not-exist/media").status_code == 404
    assert client.get("/api/v1/jobs/does-not-exist/source").status_code == 404
    assert (
        client.get("/api/v1/jobs/..%2F..%2Fetc%2Fpasswd/source").status_code
        in (404, 422)
    )
