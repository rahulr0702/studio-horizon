"""Per-stage bookkeeping shared by local and Celery execution (D5).

Each job carries a list of stages (``stages_json``): key, label, status
(pending | running | completed | failed | cancelled), started_at, finished_at,
progress, detail, error. Until now only the local coordinator maintained it,
so under Celery every stage stayed "pending" even for completed jobs and a
failed stage was never identified.

``mark`` changes one stage in a list (used by the local coordinator, which owns
its list in memory). ``record`` does the same for a job in the database (used by
the Celery task base class around every pipeline task).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

STARTED, COMPLETED, FAILED, CANCELLED = "started", "completed", "failed", "cancelled"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stage_keys() -> tuple[str, ...]:
    from orchestration.local_pipeline import STAGES

    return tuple(stage["key"] for stage in STAGES)


def _find(stages: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """The stage with ``key``; appended (pending) if an older list lacks it."""
    for stage in stages:
        if stage.get("key") == key:
            return stage
    stage = {"key": key, "label": key.replace("_", " ").title(), "status": "pending",
             "progress": 0, "started_at": None, "finished_at": None, "detail": None, "error": None}
    stages.append(stage)
    return stage


def mark(stages: list[dict[str, Any]], key: str, event: str, *,
         error: str | None = None, detail: str | None = None) -> dict[str, Any]:
    """Apply one stage event to ``stages`` in place and return the stage."""
    stage = _find(stages, key)
    if event == STARTED:
        stage.update(status="running", started_at=stage.get("started_at") or _now(),
                     finished_at=None, error=None, detail=detail)
    elif event == COMPLETED:
        stage.update(status="completed", finished_at=_now(), progress=100)
        if detail:
            stage["detail"] = detail
    elif event == FAILED:
        stage.update(status="failed", finished_at=_now(), error=error)
    elif event == CANCELLED:
        if stage.get("status") == "running":
            stage.update(status="cancelled", finished_at=_now())
    else:
        raise ValueError(f"unknown stage event {event!r}")
    return stage


def record(video_id: str, key: str, event: str, *,
           error: str | None = None, detail: str | None = None) -> bool:
    """Persist one stage event for a job. Returns False when the job or the
    stage key does not exist (nothing is written)."""
    from infrastructure.database.repository import default_repository
    from orchestration.local_pipeline import fresh_stages

    if key not in stage_keys():
        return False
    job = default_repository.get_job(video_id)
    if job is None:
        return False
    try:
        stages = json.loads(job.stages_json) if job.stages_json else []
    except (TypeError, ValueError):
        stages = []
    if not isinstance(stages, list) or not stages:
        stages = fresh_stages()
    if event == FAILED and job.status == "cancelled":
        # A stage that stops because the job was cancelled did not fail.
        event = CANCELLED
    mark(stages, key, event, error=error, detail=detail)
    update: dict[str, Any] = {"stages": stages}
    if event in (STARTED, FAILED):
        update["current_stage"] = key
    default_repository.update_job(video_id, **update)
    return True
