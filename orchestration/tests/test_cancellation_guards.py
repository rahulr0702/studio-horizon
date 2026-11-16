"""Regression tests for cancellation guards in task dispatch and export."""

from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from orchestration.tasks import export as export_module
from orchestration.tasks.dispatch import dispatch_next


def _cancelled_job() -> str:
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="youtube",
        source_url="https://youtu.be/cancelled01",
    )
    default_job_tracker.update(
        video_id,
        status="cancelled",
        current_stage="cancelled",
    )
    return video_id


def test_dispatch_next_skips_cancelled_job(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    task = MagicMock()
    task.name = "orchestration.tasks.rendering.render_clips"

    dispatch_next(task, video_id=_cancelled_job())

    task.delay.assert_not_called()


def test_dispatch_next_still_dispatches_non_cancelled_job(
    monkeypatch: pytest.MonkeyPatch,
):
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="youtube",
        source_url="https://youtu.be/activejob1",
    )
    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    task = MagicMock()
    task.name = "orchestration.tasks.rendering.render_clips"

    dispatch_next(task, video_id=video_id)

    task.delay.assert_called_once_with(video_id=video_id)


def test_export_does_not_complete_job_cancelled_during_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    video_id = uuid.uuid4().hex
    default_job_tracker.create(
        video_id=video_id,
        source_type="local",
        source_url=str(tmp_path / "source.mp4"),
        config={"profile": "tiktok"},
    )
    default_job_tracker.update(
        video_id,
        status="exporting",
        current_stage="export",
        progress=94.0,
    )

    output = cfg.RENDERED_DIR / video_id[:2] / video_id / "clip.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"rendered-clip")

    clip_id = uuid.uuid4().hex
    default_repository.save_clip_candidates(
        video_id,
        [
            {
                "clip_id": clip_id,
                "rank": 1,
                "start_time": 0.0,
                "end_time": 10.0,
                "engagement_score": 0.9,
                "transcript_excerpt": "test clip",
                "reasons": ["hook"],
                "segment_indices": [0],
                "ranking_metadata": {},
                "render_status": "ready",
            }
        ],
    )
    default_repository.update_clip(
        clip_id,
        output_path=str(output),
        render_status="ready",
    )

    original_persist = export_module._persist_export_manifest

    def cancel_then_persist(target_video_id, manifest):
        default_job_tracker.update(
            target_video_id,
            status="cancelled",
            current_stage="cancelled",
        )
        return original_persist(target_video_id, manifest)

    monkeypatch.setattr(
        export_module,
        "_persist_export_manifest",
        cancel_then_persist,
    )

    result = export_module.export_clips.apply(
        kwargs={"video_id": video_id}
    ).get()

    assert result["success"] is False
    assert result["error"] == "Job cancelled"

    job = default_repository.get_job(video_id)
    assert job is not None
    assert job.status == "cancelled"
    assert job.current_stage == "cancelled"
