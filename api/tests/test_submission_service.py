"""Regression tests for job submission, dispatch, and terminal reuse."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from api.schemas.jobs import JobState
from api.services.submission_service import SubmissionService
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker


def _youtube_url() -> str:
    return f"https://youtu.be/{uuid.uuid4().hex[:11]}"


@pytest.mark.parametrize("terminal_status", ["completed", "failed", "cancelled"])
def test_resubmitting_same_url_creates_an_independent_project(
    terminal_status: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """B2: a repeat submission never reopens or overwrites the earlier project.

    (Replaces the pre-B2 behaviour, where resubmitting a finished job reset
    it to queued and discarded its state and edits.)
    """
    service = SubmissionService()
    monkeypatch.setattr(service, "dispatch", lambda video_id: True)
    url = _youtube_url()

    first = service.submit_youtube(
        url, extract_audio=False, clip_count=2, title="First submission",
        owner_id=None,
    )
    assert first.status == JobState.QUEUED
    default_job_tracker.update(
        first.job_id, status=terminal_status, progress=100.0,
        current_stage=terminal_status, error_message="previous terminal error",
    )

    second = service.submit_youtube(
        url, extract_audio=True, clip_count=3, title="Resubmitted", owner_id=None,
    )

    assert second.job_id != first.job_id
    assert second.status == JobState.QUEUED

    original = default_repository.get_job(first.job_id)
    assert original.status == terminal_status          # untouched
    assert original.progress == 100.0
    assert original.error_message == "previous terminal error"
    assert original.title == "First submission"
    assert json.loads(original.config_json)["clip_count"] == 2

    fresh = default_repository.get_job(second.job_id)
    assert fresh.status == "queued" and fresh.title == "Resubmitted"
    config = json.loads(fresh.config_json)
    assert config["clip_count"] == 3 and config["extract_audio"] is True
    assert all(stage["status"] == "pending" for stage in json.loads(fresh.stages_json))
    # Both remember which source they came from (for future cache reuse).
    assert original.content_hash and original.content_hash == fresh.content_hash


def test_celery_dispatch_failure_is_not_reported_as_queued(
    monkeypatch: pytest.MonkeyPatch,
):
    from orchestration.celery_app import default_celery_app

    service = SubmissionService()
    monkeypatch.setattr(cfg, "TASK_MODE", "celery")

    def fail_dispatch(*args, **kwargs):
        raise RuntimeError("broker unavailable")

    monkeypatch.setattr(default_celery_app, "send_task", fail_dispatch)

    response = service.submit_youtube(
        _youtube_url(),
        extract_audio=False,
    )

    assert response.status == JobState.FAILED
    assert "could not be queued" in response.message

    job = default_repository.get_job(response.job_id)
    assert job is not None
    assert job.status == "failed"
    assert "could not be queued" in (job.error_message or "")


def test_dispatch_failure_does_not_fail_an_already_active_job(
    monkeypatch: pytest.MonkeyPatch,
):
    service = SubmissionService()
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="youtube",
        source_url=_youtube_url(),
    )
    default_job_tracker.update(
        video_id,
        status="processing",
        current_stage="transcription",
    )
    monkeypatch.setattr(service, "dispatch", lambda _video_id: False)

    message = service._queue_job(
        video_id,
        success_message="queued",
    )

    assert message == "Job is already processing"
    assert default_repository.get_job(video_id).status == "processing"


def test_dispatch_metadata_write_failure_is_not_a_dispatch_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    from orchestration.celery_app import default_celery_app

    service = SubmissionService()
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="youtube",
        source_url=_youtube_url(),
        config={"extract_audio": False},
    )

    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    monkeypatch.setattr(default_celery_app, "send_task", lambda *a, **k: None)

    def fail_update(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(default_job_tracker, "update", fail_update)

    assert service.dispatch(video_id) is True


def test_celery_dispatch_uses_persisted_extract_audio(
    monkeypatch: pytest.MonkeyPatch,
):
    from orchestration.celery_app import default_celery_app

    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="youtube",
        source_url=_youtube_url(),
        config={"extract_audio": False},
    )

    captured: dict = {}

    def capture_dispatch(*args, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    monkeypatch.setattr(default_celery_app, "send_task", capture_dispatch)

    service = SubmissionService()
    assert service.dispatch(video_id) is True
    assert captured["kwargs"]["extract_audio"] is False

    job = default_repository.get_job(video_id)
    config = json.loads(job.config_json)
    assert config["dispatched"] is True


def test_upload_respects_extract_audio_form(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from api.services.submission_service import default_submission_service

    monkeypatch.setattr(
        default_submission_service,
        "dispatch",
        lambda video_id: True,
    )

    response = client.post(
        "/api/v1/jobs/upload",
        files={"file": ("demo.mp4", b"\x00" * 2048, "video/mp4")},
        data={"extract_audio": "false"},
    )
    assert response.status_code == 201, response.text

    job = default_repository.get_job(response.json()["job_id"])
    assert job is not None
    config = json.loads(job.config_json)
    assert config["extract_audio"] is False
