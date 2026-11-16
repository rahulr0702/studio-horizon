"""Stage bookkeeping under Celery (D5) and shared with the local coordinator.

Before: only the local coordinator wrote ``stages_json``; under Celery every
stage stayed "pending", even for completed jobs, and a failed stage was never
identified. Tasks here run through Celery's own execution path (``apply``),
which calls ``HorizonTask.__call__`` and, on a final exception, ``on_failure``.
"""

from __future__ import annotations

import json
import uuid

import pytest

from infrastructure.database.repository import default_repository
from orchestration import stage_tracking
from orchestration.celery_app import default_celery_app
from orchestration.local_pipeline import STAGES, fresh_stages
from orchestration.tasks.base import HorizonTask
from orchestration.tasks.dispatch import SUPPRESS_AUTO_DISPATCH

KEYS = [s["key"] for s in STAGES]


def _task(stage: str, behaviour):
    name = f"tests.stage_tracking.{stage}.{uuid.uuid4().hex[:8]}"

    @default_celery_app.task(base=HorizonTask, bind=True, name=name, stage_name=stage, max_retries=0)
    def run(self, video_id: str, **_kwargs):
        return behaviour(video_id)

    return run


def _job(status="queued") -> str:
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local", stages=fresh_stages(), status=status)
    return vid


def _stages(vid) -> dict[str, dict]:
    return {s["key"]: s for s in json.loads(default_repository.get_job(vid).stages_json)}


# ── shared mark() ─────────────────────────────────────────────────────────────

def test_mark_transitions():
    stages = fresh_stages()
    s = stage_tracking.mark(stages, "transcription", stage_tracking.STARTED)
    assert s["status"] == "running" and s["started_at"] and s["finished_at"] is None
    started = s["started_at"]
    stage_tracking.mark(stages, "transcription", stage_tracking.STARTED)
    assert s["started_at"] == started                         # a restart keeps the first start time
    stage_tracking.mark(stages, "transcription", stage_tracking.COMPLETED, detail="ok")
    assert (s["status"], s["progress"], s["detail"]) == ("completed", 100, "ok") and s["finished_at"]
    f = stage_tracking.mark(stages, "rendering", stage_tracking.FAILED, error="boom")
    assert (f["status"], f["error"]) == ("failed", "boom")
    c = stage_tracking.mark(stages, "export", stage_tracking.CANCELLED)
    assert c["status"] == "pending"                           # only a running stage becomes cancelled


def test_mark_appends_a_stage_missing_from_an_older_list():
    stages = [s for s in fresh_stages() if s["key"] != "intelligence"]
    stage_tracking.mark(stages, "intelligence", stage_tracking.STARTED)
    assert any(s["key"] == "intelligence" and s["status"] == "running" for s in stages)


# ── Celery tasks ──────────────────────────────────────────────────────────────

def test_successful_task_marks_its_stage_completed():
    vid = _job()
    _task("normalization", lambda v: {"success": True}).apply(kwargs={"video_id": vid})
    stage = _stages(vid)["normalization"]
    assert stage["status"] == "completed" and stage["started_at"] and stage["finished_at"]
    assert default_repository.get_job(vid).current_stage == "normalization"


def test_handled_failure_marks_the_actual_failed_stage():
    vid = _job()
    _task("acquisition", lambda v: {"success": False, "error": "ffprobe returned error"}).apply(
        kwargs={"video_id": vid})
    stages = _stages(vid)
    assert stages["acquisition"]["status"] == "failed"
    assert stages["acquisition"]["error"] == "ffprobe returned error"
    assert all(stages[k]["status"] == "pending" for k in KEYS if k != "acquisition")
    assert default_repository.get_job(vid).current_stage == "acquisition"


def test_exception_after_retries_marks_the_stage_failed():
    vid = _job()

    def explode(_v):
        raise RuntimeError("model load failed")

    _task("transcription", explode).apply(kwargs={"video_id": vid}, throw=False)
    stage = _stages(vid)["transcription"]
    assert stage["status"] == "failed" and "model load failed" in stage["error"]


def test_task_stopped_by_cancellation_is_not_reported_as_failed():
    vid = _job()

    def cancel_midway(v):
        default_repository.update_job(v, status="cancelled", current_stage="cancelled")
        return {"success": False, "error": "Job cancelled"}

    _task("export", cancel_midway).apply(kwargs={"video_id": vid})
    assert _stages(vid)["export"]["status"] == "cancelled"
    assert default_repository.get_job(vid).current_stage == "cancelled"


def test_full_pipeline_through_celery_marks_every_stage_completed():
    vid = _job()
    for key in KEYS:
        _task(key, lambda v: {"success": True}).apply(kwargs={"video_id": vid})
    stages = _stages(vid)
    assert [stages[k]["status"] for k in KEYS] == ["completed"] * len(KEYS)
    starts = [stages[k]["started_at"] for k in KEYS]
    assert starts == sorted(starts)


def test_local_coordinator_keeps_ownership_of_the_stage_list():
    vid = _job()
    token = SUPPRESS_AUTO_DISPATCH.set(True)
    try:
        _task("normalization", lambda v: {"success": True}).apply(kwargs={"video_id": vid})
    finally:
        SUPPRESS_AUTO_DISPATCH.reset(token)
    assert _stages(vid)["normalization"]["status"] == "pending"


def test_standalone_clip_render_does_not_touch_project_stages():
    vid = _job(status="completed")
    _task("rendering", lambda v: {"success": True}).apply(kwargs={"video_id": vid, "standalone": True})
    assert _stages(vid)["rendering"]["status"] == "pending"


def test_unknown_job_or_stage_writes_nothing():
    assert stage_tracking.record("no-such-job", "acquisition", stage_tracking.STARTED) is False
    vid = _job()
    assert stage_tracking.record(vid, "not-a-stage", stage_tracking.STARTED) is False


@pytest.mark.parametrize("bad", ["[]", "not json"])
def test_record_rebuilds_a_missing_or_broken_stage_list(bad):
    from sqlalchemy import update

    from infrastructure.database.models import MediaJob

    vid = _job()
    with default_repository.engine.begin() as conn:
        conn.execute(update(MediaJob).where(MediaJob.video_id == vid).values(stages_json=bad))
    assert stage_tracking.record(vid, "acquisition", stage_tracking.STARTED)
    assert _stages(vid)["acquisition"]["status"] == "running"
