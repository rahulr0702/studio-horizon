"""Stage 0: queue visibility, cancellation, retry and attempt history.

Uses the real local coordinator (thread pool, bookkeeping, cancel/retry
logic, API responses). Only the heavy stage execution is replaced by a gate
the test opens, so the race conditions behind the 2026-11-13 failure
(a cancelled job still sitting in the queue, a run that is still stopping)
can be reproduced deterministically. Temporary DB and storage only.
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

import pytest

import orchestration.local_pipeline as lp
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from orchestration.local_pipeline import LocalPipelineCoordinator, fresh_stages


class GatedCoordinator(LocalPipelineCoordinator):
    """Real coordinator; each job "runs" until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.started: list[str] = []
        self.gates: dict[str, threading.Event] = {}
        self.finished = threading.Condition()
        self.done: list[str] = []

    def gate(self, video_id: str) -> threading.Event:
        return self.gates.setdefault(video_id, threading.Event())

    def _execute_job(self, video_id, cancel_event):  # noqa: ANN001
        self.started.append(video_id)
        default_repository.update_job(video_id, status="downloading", current_stage="acquisition")
        gate = self.gate(video_id)
        while not gate.wait(0.01):
            if cancel_event.is_set():
                break
        try:
            if cancel_event.is_set():
                self._mark_cancelled(video_id, "acquisition")
            else:
                default_repository.update_job(video_id, status="completed", progress=100.0)
        finally:
            with self.finished:
                self.done.append(video_id)
                self.finished.notify_all()

    def wait_started(self, video_id: str, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while video_id not in self.started:
            assert time.monotonic() < deadline, f"{video_id} never started"
            time.sleep(0.005)

    def wait_done(self, video_id: str, timeout: float = 5.0) -> None:
        with self.finished:
            assert self.finished.wait_for(lambda: video_id in self.done, timeout), f"{video_id} never finished"
        deadline = time.monotonic() + timeout
        while self.is_active(video_id):  # done-callback bookkeeping
            assert time.monotonic() < deadline
            time.sleep(0.005)


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setattr(cfg, "TASK_MODE", "local")
    monkeypatch.setattr(cfg, "LOCAL_JOB_CONCURRENCY", 1)
    pipeline = GatedCoordinator()
    monkeypatch.setattr(lp, "local_pipeline", pipeline)
    yield pipeline
    for gate in list(pipeline.gates.values()):
        gate.set()
    pipeline.shutdown()


@pytest.fixture
def source_file(tmp_path) -> Path:
    path = tmp_path / "source.mp4"
    path.write_bytes(b"\x00" * 64)
    return path


def _job(owner_id: str | None, source: Path, **kw) -> str:
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local", source_url=str(source), owner_id=owner_id,
                                  stages=fresh_stages(), **kw)
    return vid


def _submit(coordinator, owner, source, n):
    ids = [_job(owner, source) for _ in range(n)]
    for vid in ids:
        assert coordinator.submit(vid)
    return ids


# ── queue position ──────────────────────────────────────────────────────────

def test_queue_position_is_reported_for_waiting_and_running_jobs(client, coordinator, source_file):
    a, b, c = _submit(coordinator, client.user["id"], source_file, 3)
    coordinator.wait_started(a)

    body = {vid: client.get(f"/api/v1/jobs/{vid}").json() for vid in (a, b, c)}
    assert body[a]["queue"]["state"] == "running" and body[a]["queue"]["position"] is None
    assert body[b]["queue"] == {"state": "waiting", "position": 1, "ahead": 1, "workers": 1,
                                "running": 1, "waiting": 2}
    assert body[c]["queue"]["position"] == 2 and body[c]["queue"]["ahead"] == 2
    assert body[b]["status"] == "queued"

    coordinator.gate(a).set()
    coordinator.wait_started(b)
    assert client.get(f"/api/v1/jobs/{c}").json()["queue"]["position"] == 1
    for vid in (b, c):
        coordinator.gate(vid).set()
    coordinator.wait_done(c)
    finished = client.get(f"/api/v1/jobs/{c}").json()
    assert finished["status"] == "completed" and finished["queue"] is None


def test_duplicate_submission_while_queued_is_not_queued_twice(client, coordinator, source_file):
    a, b = _submit(coordinator, client.user["id"], source_file, 2)
    coordinator.wait_started(a)
    again = coordinator.submit(b)
    assert not again and again.reason == "already_queued"
    assert coordinator.queue_state(b).position == 1


# ── cancellation ───────────────────────────────────────────────────────────

def test_cancelling_a_waiting_job_removes_it_from_the_queue(client, coordinator, source_file):
    a, b, c = _submit(coordinator, client.user["id"], source_file, 3)
    coordinator.wait_started(a)

    assert client.delete(f"/api/v1/jobs/{b}").status_code in (200, 204)
    assert coordinator.queue_state(b) is None
    assert not coordinator.is_active(b)
    assert coordinator.queue_state(c).position == 1  # moved up
    assert client.get(f"/api/v1/jobs/{b}").json()["status"] == "cancelled"

    coordinator.gate(a).set()
    coordinator.gate(c).set()
    coordinator.wait_done(c)
    assert b not in coordinator.started  # it never ran


def test_cancelling_a_running_job_stops_it(client, coordinator, source_file):
    (a,) = _submit(coordinator, client.user["id"], source_file, 1)
    coordinator.wait_started(a)
    assert coordinator.cancel(a) == "stopping"
    coordinator.wait_done(a)
    assert default_repository.get_job(a).status == "cancelled"


# ── retry ──────────────────────────────────────────────────────────────────

def test_retry_after_cancelling_a_queued_job_is_accepted(client, coordinator, source_file):
    """The 2026-11-13 incident: cancel while waiting, then retry."""
    a, b = _submit(coordinator, client.user["id"], source_file, 2)
    coordinator.wait_started(a)
    client.delete(f"/api/v1/jobs/{b}")

    response = client.post(f"/api/v1/jobs/{b}/retry")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "queued" and body["error_message"] is None
    assert body["queue"]["state"] == "waiting" and body["queue"]["position"] == 1
    assert body["attempts"][-1]["ended_status"] == "cancelled"

    coordinator.gate(a).set()
    coordinator.gate(b).set()
    coordinator.wait_done(b)
    assert default_repository.get_job(b).status == "completed"


def test_retry_while_previous_run_is_stopping_is_refused_without_changes(client, coordinator, source_file):
    (a,) = _submit(coordinator, client.user["id"], source_file, 1)
    coordinator.wait_started(a)
    default_repository.update_job(a, status="cancelled")  # what DELETE does first
    with coordinator._lock:  # cancel requested but the stage has not reached a checkpoint
        coordinator._cancel_events[a].set()
    # Hold the stage so the run is still "stopping".
    original = coordinator._mark_cancelled
    release = threading.Event()
    coordinator._mark_cancelled = lambda vid, stage: (release.wait(5), original(vid, stage))
    before = default_repository.get_job(a)

    response = client.post(f"/api/v1/jobs/{a}/retry")
    assert response.status_code == 409
    assert "still stopping" in response.json()["error"]["message"]
    after = default_repository.get_job(a)
    assert (after.status, after.stages_json, after.config_json) == (before.status, before.stages_json,
                                                                      before.config_json)

    release.set()
    coordinator.wait_done(a)
    assert client.post(f"/api/v1/jobs/{a}/retry").status_code == 200


def test_retry_keeps_history_and_reports_the_real_previous_error(client, coordinator, source_file):
    vid = _job(client.user["id"], source_file, status="failed")
    stages = fresh_stages()
    stages[2].update(status="failed", error="Whisper model could not be loaded: permission denied")
    default_repository.update_job(vid, status="failed", current_stage="transcription", stages=stages,
                                  error_message="Transcribe speech failed: permission denied",
                                  config={"clip_count": 5, "failure_code": "model_unavailable"})

    body = client.post(f"/api/v1/jobs/{vid}/retry").json()
    first = body["attempts"][0]
    assert first == first | {
        "attempt": 1, "ended_status": "failed", "stage": "transcription",
        "stage_label": "Transcribe speech",
        "stage_error": "Whisper model could not be loaded: permission denied",
        "message": "Transcribe speech failed: permission denied",
        "failure_code": "model_unavailable", "superseded_by": "retry",
    }
    assert body["error_message"] is None and body["error_code"] is None
    assert "attempt_history" not in body["config"]  # exposed once, as `attempts`

    coordinator.gate(vid).set()
    coordinator.wait_done(vid)
    default_repository.update_job(vid, status="failed", error_message="second failure")
    again = client.post(f"/api/v1/jobs/{vid}/retry").json()
    assert [a["message"] for a in again["attempts"]] == [
        "Transcribe speech failed: permission denied", "second failure"]


def test_retry_with_missing_source_explains_the_real_cause(client, coordinator, tmp_path):
    gone = tmp_path / "deleted.mp4"
    vid = _job(client.user["id"], gone, status="failed")
    default_repository.update_job(vid, status="failed", error_message="original failure")

    response = client.post(f"/api/v1/jobs/{vid}/retry")
    assert response.status_code == 422
    message = response.json()["error"]["message"]
    assert "original file is no longer on the server" in message
    assert "no worker" not in message

    job = client.get(f"/api/v1/jobs/{vid}").json()
    assert job["status"] == "failed" and job["error_code"] == "dispatch_source_unavailable"
    assert job["attempts"][-1]["message"] == "original failure"  # not erased


def test_retry_of_an_active_job_is_still_rejected(client, coordinator, source_file):
    (a,) = _submit(coordinator, client.user["id"], source_file, 1)
    coordinator.wait_started(a)
    assert client.post(f"/api/v1/jobs/{a}/retry").status_code == 409


def test_queue_and_history_are_owner_scoped(client, app, coordinator, source_file):
    from fastapi.testclient import TestClient

    from .conftest import WEB_HEADERS, register

    (a,) = _submit(coordinator, client.user["id"], source_file, 1)
    other = TestClient(app, headers=WEB_HEADERS)
    other.user = register(other)
    assert other.get(f"/api/v1/jobs/{a}").status_code == 404
    assert other.post(f"/api/v1/jobs/{a}/retry").status_code == 404
    assert other.delete(f"/api/v1/jobs/{a}").status_code == 404
    coordinator.gate(a).set()


# ── recovery after restart ──────────────────────────────────────────────────

def test_recovery_skips_unowned_and_stale_jobs_and_archives_the_interrupted_attempt(
        client, coordinator, source_file, monkeypatch):
    owner = client.user["id"]
    fresh = _job(owner, source_file, config={"dispatched": True})
    unowned = _job(None, source_file, config={"dispatched": True})
    stale = _job(owner, source_file, config={"dispatched": True})
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import update

    from infrastructure.database.models import MediaJob
    with default_repository.engine.begin() as conn:
        conn.execute(update(MediaJob).where(MediaJob.video_id == stale)
                     .values(created_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=3)))
    default_repository.update_job(fresh, status="transcribing", error_message="interrupted by restart")

    assert coordinator.recover_jobs() >= 1  # the shared test DB may hold other tests' jobs
    assert coordinator.queue_state(fresh) is not None
    assert coordinator.queue_state(unowned) is None and coordinator.queue_state(stale) is None
    attempts = client.get(f"/api/v1/jobs/{fresh}").json()["attempts"]
    assert attempts[-1]["superseded_by"] == "server_restart"
    assert attempts[-1]["message"] == "interrupted by restart"
    coordinator.gate(fresh).set()


def test_cancelled_running_job_reports_stopping_and_cannot_be_retried_yet(client, coordinator, source_file):
    (a,) = _submit(coordinator, client.user["id"], source_file, 1)
    coordinator.wait_started(a)
    original = coordinator._mark_cancelled
    release = threading.Event()
    coordinator._mark_cancelled = lambda vid, stage: (release.wait(5), original(vid, stage))

    assert client.delete(f"/api/v1/jobs/{a}").status_code in (200, 204)
    body = client.get(f"/api/v1/jobs/{a}").json()
    assert body["status"] == "cancelled"
    assert body["queue"]["state"] == "stopping" and body["can_retry"] is False

    release.set()
    coordinator.wait_done(a)
    body = client.get(f"/api/v1/jobs/{a}").json()
    assert body["queue"] is None and body["can_retry"] is True


def test_stale_interrupted_job_is_failed_with_a_restart_message_and_can_be_retried(
        client, coordinator, source_file):
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import update

    from infrastructure.database.models import MediaJob

    owner = client.user["id"]
    stale = _job(owner, source_file, config={"dispatched": True})
    unowned_stale = _job(None, source_file, config={"dispatched": True})
    stages = fresh_stages()
    stages[0]["status"] = "completed"
    stages[2]["status"] = "running"
    for vid in (stale, unowned_stale):
        default_repository.update_job(vid, status="transcribing", current_stage="transcription", stages=stages)
    with default_repository.engine.begin() as conn:
        conn.execute(update(MediaJob).where(MediaJob.video_id.in_([stale, unowned_stale]))
                     .values(created_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=3)))

    coordinator.recover_jobs()

    body = client.get(f"/api/v1/jobs/{stale}").json()
    assert body["status"] == "failed" and body["queue"] is None
    assert "interrupted by a server restart" in body["error_message"]
    assert body["error_code"] == "interrupted_by_restart" and body["error_recoverable"] is True
    assert body["can_retry"] is True
    assert body["attempts"][-1]["superseded_by"] == "server_restart"
    assert body["attempts"][-1]["stage"] == "transcription"
    assert [s["status"] for s in body["stages"]][2] == "failed"
    # Unowned legacy rows are left exactly as they were.
    assert default_repository.get_job(unowned_stale).status == "transcribing"

    retried = client.post(f"/api/v1/jobs/{stale}/retry")
    assert retried.status_code == 200 and retried.json()["status"] == "queued"
    # Recovery may also have resumed other tests' jobs from the shared test DB.
    with coordinator._lock:
        pending = [*coordinator._waiting, *coordinator._running]
    for vid in pending:
        coordinator.gate(vid).set()
    coordinator.wait_done(stale, timeout=30)
    assert default_repository.get_job(stale).status == "completed"


def test_celery_job_queued_for_its_next_stage_reports_waiting_not_running(monkeypatch):
    """Cycle 5: the status names the next stage as soon as it is queued, so a job
    waiting for the single media worker read "Rendering" for 35-50 min."""
    from api.services.job_service import _queue_info

    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    queued = [{"key": "clip_detection", "status": "completed"}, {"key": "rendering", "status": "pending"}]
    started = [{"key": "clip_detection", "status": "completed"}, {"key": "rendering", "status": "running"}]
    assert _queue_info("v", "rendering", queued).state == "waiting"
    assert _queue_info("v", "rendering", started).state == "running"
    assert _queue_info("v", "completed", started) is None
