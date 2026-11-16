"""Find Celery jobs that nothing will ever advance, end them, and retry a few times.

A job is stuck when it is in an active state, no task holds its lock, no
message for it waits in any queue, and it has not changed for STUCK_AFTER.
Seen in cycle 5: a hard-killed or SIGKILLed worker left jobs "transcribing" or
"rendering" with their message parked until the 75 min visibility timeout,
and 16 jobs from earlier runs sat in active states for days.

An unacknowledged message whose job has no lock belongs to a dead worker (a
live one holds the lock from its first second; prefetch is one task per
process), so it does not count as live. Recovery goes through the normal
retry path: the claim refuses while any task holds the job and starts a new
run, so the old message, when it is finally redelivered, is skipped as stale.
No duplicate commits, bounded attempts, nothing done for unowned rows.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.observability.storage_logger import default_storage_logger

ACTIVE = ("queued", "downloading", "normalizing", "transcribing", "analyzing",
          "clip_detecting", "rendering", "exporting")
STUCK_AFTER_SECONDS = 600       # far above a stage hand-off (seconds) and the 60 s lock TTL
MAX_AUTO_RECOVERIES = 2
INTERVAL_SECONDS = 60


def _queued_payloads(redis) -> list[bytes]:
    from orchestration.celery_app import default_celery_app

    out: list[bytes] = []
    for queue in default_celery_app.conf.task_queues:
        out.extend(redis.lrange(queue.name, 0, -1))
    return out


def _idle_seconds(job: Any) -> float:
    updated = job.updated_at or job.created_at
    if updated is None:
        return 0.0
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - updated).total_seconds()


def find_stuck(redis, jobs: list[Any] | None = None) -> list[Any]:
    from orchestration import task_ownership

    if jobs is None:
        jobs = [job for status in ACTIVE for job in default_repository.list_jobs(status=status, limit=500)]
    waiting = _queued_payloads(redis)
    return [job for job in jobs
            if _idle_seconds(job) > STUCK_AFTER_SECONDS
            and not task_ownership.is_locked(job.video_id)
            and not any(job.video_id.encode() in payload for payload in waiting)]


def recover(job: Any) -> str:
    """End one stuck job as failed (retryable) and retry it if allowed."""
    from api.services.job_service import RetryRejected, _run_of, default_job_service
    from orchestration import task_ownership

    if getattr(job, "owner_id", None) is None:
        return "skipped_unowned"
    # Take the job atomically first: refused while any task holds it, and the
    # new run makes every message of the old one stale.
    epoch = task_ownership.claim(job.video_id, floor=_run_of(job.config_json))
    if epoch is None:
        return "skipped_busy"
    hold = task_ownership.Ownership.hold(job.video_id, epoch)
    try:
        config = json.loads(job.config_json or "{}")
        config = config if isinstance(config, dict) else {}
        recoveries = int(config.get("auto_recoveries", 0))
        config["run_epoch"] = epoch
        config["failure_code"] = "interrupted"
        config["failure_recoverable"] = True
        too_old = (cfg.RECOVERY_MAX_AGE_HOURS > 0
                   and _idle_seconds(job) > cfg.RECOVERY_MAX_AGE_HOURS * 3600)
        retry = not too_old and recoveries < MAX_AUTO_RECOVERIES
        if retry:
            config["auto_recoveries"] = recoveries + 1
        message = ("Processing stopped unexpectedly (the worker was interrupted). "
                   + ("Retrying automatically." if retry else "Retry the project."))
        stages = json.loads(job.stages_json or "[]")
        stages = stages if isinstance(stages, list) else []
        for stage in stages:
            if isinstance(stage, dict) and stage.get("status") == "running":
                stage.update(status="failed", error="The worker was interrupted")
        default_repository.update_job(job.video_id, status="failed", error_message=message,
                                      config=config, stages=stages or None)
    finally:
        hold.release()
    default_storage_logger.warning(
        "Stuck job ended", extra={"video_id": job.video_id, "previous_status": job.status,
                                  "idle_seconds": round(_idle_seconds(job)), "auto_retry": retry,
                                  "auto_recoveries": config.get("auto_recoveries", recoveries)})
    if not retry:
        return "failed"
    try:
        default_job_service.retry_job(job.video_id)
        return "retried"
    except (RetryRejected, ValueError) as exc:
        default_storage_logger.warning("Automatic retry refused",
                                       extra={"video_id": job.video_id, "reason": str(exc)})
        return "failed"


def reconcile() -> dict[str, str]:
    """One pass. Celery mode only (local mode resumes jobs at startup)."""
    from orchestration import task_ownership

    redis = task_ownership.client() if cfg.TASK_MODE == "celery" else None
    if redis is None:
        return {}
    outcome: dict[str, str] = {}
    for job in find_stuck(redis):
        if getattr(job, "owner_id", None) is None:
            continue          # nobody can see or retry it; not reported every pass (log noise)
        try:
            outcome[job.video_id] = recover(job)
        except Exception as exc:  # noqa: BLE001 - one bad row must not stop the pass
            outcome[job.video_id] = "error"
            default_storage_logger.error("Stuck job could not be recovered",
                                         extra={"video_id": job.video_id, "error": str(exc)})
    return outcome
