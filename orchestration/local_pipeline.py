"""In-process pipeline coordinator for local ReelIQ runs.

Local mode exists so a checkout can process real uploads without Redis or
Celery. It drives the exact same stage tasks as the Compose stack, sequentially,
and persists real stage progress between them. Celery remains the execution
mode for Docker deployments.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from orchestration import stage_tracking
from orchestration.tasks.dispatch import SUPPRESS_AUTO_DISPATCH

STAGES: tuple[dict[str, Any], ...] = (
    {"key": "acquisition", "label": "Ingest media", "progress": 2},
    {"key": "normalization", "label": "Prepare video", "progress": 15},
    {"key": "transcription", "label": "Transcribe speech", "progress": 20},
    {"key": "intelligence", "label": "Understand content", "progress": 52},
    {"key": "clip_detection", "label": "Find the best moments", "progress": 64},
    {"key": "rendering", "label": "Render clips", "progress": 75},
    {"key": "export", "label": "Package downloads", "progress": 94},
)

_STAGE_INDEX = {stage["key"]: index for index, stage in enumerate(STAGES)}


def fresh_stages() -> list[dict[str, Any]]:
    """Return a new serialisable stage plan for a job."""
    return [
        {
            "key": stage["key"],
            "label": stage["label"],
            "status": "pending",
            "progress": 0,
            "started_at": None,
            "finished_at": None,
            "detail": None,
            "error": None,
        }
        for stage in STAGES
    ]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Why a submission was not accepted. Callers turn these into accurate
# user-facing messages instead of one generic "could not start".
SUBMIT_NOT_LOCAL = "not_local_mode"
SUBMIT_NOT_FOUND = "not_found"
SUBMIT_TERMINAL = "terminal_state"
SUBMIT_SOURCE_UNAVAILABLE = "source_unavailable"
SUBMIT_ALREADY_QUEUED = "already_queued"
SUBMIT_ALREADY_RUNNING = "already_running"
SUBMIT_PREVIOUS_RUN_STOPPING = "previous_run_stopping"
SUBMIT_NO_EXECUTOR = "executor_unavailable"
SUBMIT_BROKER_UNAVAILABLE = "broker_unavailable"  # Celery mode: dispatch failed


@dataclass(frozen=True)
class SubmitResult:
    """Outcome of a submission; truthy only when the job was queued."""

    accepted: bool
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.accepted


@dataclass(frozen=True)
class QueueState:
    """Where a job is in this process's local queue."""

    state: str  # "waiting" | "running" | "stopping" (cancelled, stage still finishing)
    position: int | None  # 1-based among waiting jobs; None while running
    ahead: int  # jobs that will start before this one (running + earlier waiting)
    workers: int
    running: int
    waiting: int


def _loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        value = json.loads(raw)
        return value if isinstance(value, type(default)) else default
    except (TypeError, ValueError):
        return default


def _older_than(created_at: Any, hours: float) -> bool:
    if not created_at or not hours or hours <= 0:
        return False
    if isinstance(created_at, str):
        try:
            created_at = datetime.fromisoformat(created_at)
        except ValueError:
            return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - created_at).total_seconds() > hours * 3600


class LocalPipelineCoordinator:
    """Run one or more pipeline jobs in a bounded local thread pool."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = None
        self._futures: dict[str, Future[Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        # FIFO of submitted jobs that have not started; ``_running`` holds the
        # ones a worker thread is executing. Both are guarded by ``_lock``.
        self._waiting: list[str] = []
        self._running: set[str] = set()
        self._workers = 1
        self._started = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            workers = max(1, int(cfg.LOCAL_JOB_CONCURRENCY or 1))
            self._workers = workers
            self._executor = ThreadPoolExecutor(
                max_workers=workers,
                thread_name_prefix="reeliq-local",
            )
            self._started = True

    def shutdown(self) -> None:
        with self._lock:
            for event in self._cancel_events.values():
                event.set()
            executor = self._executor
            self._executor = None
            self._started = False
            futures = list(self._futures.values())
            self._waiting.clear()
        for future in futures:
            future.cancel()
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def is_active(self, video_id: str) -> bool:
        with self._lock:
            future = self._futures.get(video_id)
            return bool(future and not future.done())

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for f in self._futures.values() if not f.done())

    def queue_state(self, video_id: str) -> QueueState | None:
        """Queue position for a job in this process, or None if not queued."""
        with self._lock:
            running = len(self._running)
            waiting = len(self._waiting)
            if video_id in self._running:
                event = self._cancel_events.get(video_id)
                state = "stopping" if event is not None and event.is_set() else "running"
                return QueueState(state, None, 0, self._workers, running, waiting)
            if video_id in self._waiting:
                index = self._waiting.index(video_id)
                return QueueState("waiting", index + 1, running + index, self._workers,
                                  running, waiting)
        return None

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------
    def preflight(self, video_id: str) -> SubmitResult:
        """Can this job be (re)submitted now? Changes nothing except dropping
        a cancelled, never-started queue entry, which can never run anyway."""
        if cfg.TASK_MODE != "local":
            return SubmitResult(False, SUBMIT_NOT_LOCAL)
        with self._lock:
            future = self._futures.get(video_id)
            if future is None or future.done():
                return SubmitResult(True)
            event = self._cancel_events.get(video_id)
            cancelled = bool(event and event.is_set())
            if video_id in self._waiting:
                if cancelled and future.cancel():
                    self._drop(video_id)
                    return SubmitResult(True)
                return SubmitResult(False, SUBMIT_ALREADY_QUEUED)
            if cancelled:
                return SubmitResult(False, SUBMIT_PREVIOUS_RUN_STOPPING)
            return SubmitResult(False, SUBMIT_ALREADY_RUNNING)

    def submit(self, video_id: str) -> SubmitResult:
        """Queue a job for local processing.

        Returns a truthy :class:`SubmitResult` when queued; otherwise its
        ``reason`` says why (already queued or running, previous cancelled run
        still stopping, source unavailable, ...).
        """
        if cfg.TASK_MODE != "local":
            return SubmitResult(False, SUBMIT_NOT_LOCAL)

        job = default_repository.get_job(video_id)
        if job is None:
            return SubmitResult(False, SUBMIT_NOT_FOUND)
        if job.status in ("completed", "failed", "cancelled"):
            return SubmitResult(False, SUBMIT_TERMINAL)
        if not self._source_is_available(job):
            default_storage_logger.info(
                "Local job not started: source unavailable",
                extra={"video_id": video_id, "source_type": job.source_type},
            )
            return SubmitResult(False, SUBMIT_SOURCE_UNAVAILABLE)

        self.start()
        with self._lock:
            ready = self.preflight(video_id)
            if not ready:
                return ready
            event = threading.Event()
            self._cancel_events[video_id] = event
            executor = self._executor
            if executor is None:
                return SubmitResult(False, SUBMIT_NO_EXECUTOR)
            self._waiting.append(video_id)
            future = executor.submit(self._run_job, video_id, event)
            self._futures[video_id] = future
            future.add_done_callback(lambda f, vid=video_id: self._forget(vid, f))

        default_storage_logger.info(
            "Local pipeline job queued",
            extra={"video_id": video_id},
        )
        # Recovery is opt-in per job: only jobs that were genuinely dispatched
        # (or that already show real stage progress) are resumed after a
        # restart. This prevents stale test/queued rows from starting downloads.
        config = _loads(job.config_json, {})
        config["dispatched"] = True
        default_repository.update_job(video_id, config=config)
        return SubmitResult(True)

    def cancel(self, video_id: str) -> str:
        """Stop a job. Returns ``"removed_from_queue"`` (it had not started
        and never will), ``"stopping"`` (the running stage will stop at its
        next checkpoint) or ``"not_active"``."""
        with self._lock:
            event = self._cancel_events.get(video_id)
            if event is not None:
                event.set()
            future = self._futures.get(video_id)
            if future is None or future.done():
                return "not_active"
            if video_id in self._waiting and future.cancel():
                self._drop(video_id)
                outcome = "removed_from_queue"
            else:
                outcome = "stopping"
        default_storage_logger.info(
            "Local job cancellation requested",
            extra={"video_id": video_id, "outcome": outcome},
        )
        return outcome

    def recover_jobs(self) -> int:
        """Resume non-terminal jobs after a process restart."""
        if cfg.TASK_MODE != "local":
            return 0
        resumed = 0
        for status in (
            "queued",
            "downloading",
            "normalizing",
            "transcribing",
            "analyzing",
            "clip_detecting",
            "rendering",
            "exporting",
        ):
            for job in default_repository.list_jobs(status=status, limit=500):
                if not self._source_is_available(job):
                    continue
                config = _loads(job.config_json, {})
                stages = _loads(job.stages_json, [])
                has_progress = any(
                    stage.get("status") in ("running", "completed")
                    for stage in stages
                    if isinstance(stage, dict)
                )
                # Only resume jobs that were actually dispatched or that show
                # persisted stage progress. Legacy queued rows (including test
                # fixtures) are left untouched.
                if not config.get("dispatched") and not has_progress:
                    continue
                # Never resume work nobody can see (unowned legacy rows) or
                # stale jobs from long ago; they would block current users.
                if getattr(job, "owner_id", None) is None:
                    default_storage_logger.info(
                        "Recovery skipped unowned job", extra={"video_id": job.video_id})
                    continue
                from orchestration.job_history import archive_attempt

                if _older_than(job.created_at, cfg.RECOVERY_MAX_AGE_HOURS):
                    # Too old to resume automatically: end it visibly so the
                    # owner sees why it stopped and can retry it.
                    self._fail_interrupted(job, config, stages)
                    continue

                config = archive_attempt(job, config, reason="server_restart")
                # A job interrupted mid-stage has no live coordinator; reset its
                # running stage so the UI does not show a permanently stuck bar.
                changed = False
                for stage in stages:
                    if stage.get("status") == "running":
                        stage["status"] = "pending"
                        stage["started_at"] = None
                        stage["detail"] = "Resuming after server restart"
                        changed = True
                default_repository.update_job(
                    job.video_id,
                    status="queued",
                    stages=stages if changed else None,
                    current_stage="queued",
                    progress=min(float(job.progress or 0.0), 2.0),
                    config=config,
                    clear_error=True,
                )
                if self.submit(job.video_id):
                    resumed += 1
        return resumed

    @staticmethod
    def _fail_interrupted(job: Any, config: dict[str, Any], stages: list[dict[str, Any]]) -> None:
        from orchestration.job_history import archive_attempt

        message = (
            "Processing was interrupted by a server restart and was not resumed "
            f"because the project is older than {cfg.RECOVERY_MAX_AGE_HOURS:g} hours. "
            "Retry to run it again."
        )
        config = archive_attempt(job, config, reason="server_restart")
        config["failure_code"] = "interrupted_by_restart"
        config["failure_recoverable"] = True
        for stage in stages:
            if stage.get("status") == "running":
                stage.update(status="failed", finished_at=_now(), error="Interrupted by a server restart")
        default_repository.update_job(
            job.video_id,
            status="failed",
            error_message=message,
            config=config,
            stages=stages,
        )
        default_storage_logger.warning(
            "Recovery marked stale interrupted job failed",
            extra={"video_id": job.video_id, "max_age_hours": cfg.RECOVERY_MAX_AGE_HOURS},
        )

    # ------------------------------------------------------------------
    # Job execution
    # ------------------------------------------------------------------
    def _run_job(self, video_id: str, cancel_event: threading.Event) -> None:
        with self._lock:
            if video_id in self._waiting:
                self._waiting.remove(video_id)
            self._running.add(video_id)
        try:
            self._execute_job(video_id, cancel_event)
        finally:
            with self._lock:
                self._running.discard(video_id)

    def _execute_job(self, video_id: str, cancel_event: threading.Event) -> None:
        token = SUPPRESS_AUTO_DISPATCH.set(True)
        start = time.monotonic()
        current_stage = "acquisition"
        try:
            job = default_repository.get_job(video_id)
            if job is None:
                return

            if job.status in ("completed", "failed", "cancelled"):
                return

            config = _loads(job.config_json, {})
            stages = _loads(job.stages_json, [])
            if not stages:
                stages = fresh_stages()
                default_repository.update_job(video_id, stages=stages)

            default_repository.update_job(
                video_id,
                status="queued",
                current_stage="queued",
                progress=0.0,
                clear_error=True,
                stages=stages,
            )

            source_type = job.source_type or "local"
            source_url = job.source_url

            # Stage 1: acquisition -------------------------------------
            current_stage = "acquisition"
            self._begin_stage(video_id, stages, "acquisition", "downloading")
            acquisition = self._run_task(
                "orchestration.tasks.acquisition.acquire",
                video_id=video_id,
                source_url=source_url if source_type == "youtube" else None,
                source_type=source_type,
                local_file_path=source_url if source_type == "local" else None,
                extract_audio=bool(config.get("extract_audio", True)),
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(acquisition, "Ingest media")
            paths = acquisition.get("artifact_paths") or {}
            video_path = paths.get("normalized_video")
            audio_path = paths.get("audio")
            if not video_path or not Path(video_path).is_file():
                raise RuntimeError(
                    "The source was ingested but no playable video file was produced."
                )
            self._finish_stage(video_id, stages, "acquisition", "downloading")
            self._set_job(video_id, "normalizing", 15, "normalization")

            # Stage 2: normalization -----------------------------------
            current_stage = "normalization"
            self._begin_stage(video_id, stages, "normalization", "normalizing")
            normalization = self._run_task(
                "orchestration.tasks.normalization.normalise",
                video_id=video_id,
                video_path=video_path,
                audio_path=audio_path,
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(normalization, "Prepare video")
            normalized_path = normalization.get("normalized_path") or video_path
            normalized_audio = normalization.get("audio_path") or audio_path
            self._finish_stage(video_id, stages, "normalization", "normalizing")
            self._set_job(video_id, "transcribing", 20, "transcription")

            # Stage 3: transcription -----------------------------------
            current_stage = "transcription"
            self._begin_stage(video_id, stages, "transcription", "transcribing")
            transcription = self._run_task(
                "orchestration.tasks.transcription.transcribe",
                video_id=video_id,
                video_path=normalized_path,
                audio_path=normalized_audio,
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(transcription, "Transcribe speech")
            transcript_path = transcription.get("transcript_path")
            if not transcript_path or not Path(transcript_path).is_file():
                raise RuntimeError("Transcription completed without a transcript file.")
            self._finish_stage(
                video_id,
                stages,
                "transcription",
                "transcribing",
                detail=(
                    "No speech detected; using time-window clips"
                    if transcription.get("was_empty")
                    else f"{transcription.get('segment_count', 0)} transcript segments"
                ),
            )
            self._set_job(video_id, "analyzing", 52, "intelligence")

            # Stage 4: intelligence ------------------------------------
            current_stage = "intelligence"
            self._begin_stage(video_id, stages, "intelligence", "analyzing")
            intelligence = self._run_task(
                "orchestration.tasks.intelligence.run_pipeline",
                video_id=video_id,
                transcript_path=transcript_path,
                media_path=normalized_path,
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(intelligence, "Understand content")
            self._finish_stage(video_id, stages, "intelligence", "analyzing")
            self._set_job(video_id, "clip_detecting", 64, "clip_detection")

            # Stage 5: clip detection ----------------------------------
            current_stage = "clip_detection"
            self._begin_stage(video_id, stages, "clip_detection", "clip_detecting")
            detection = self._run_task(
                "orchestration.tasks.clip_detection.detect",
                video_id=video_id,
                transcript_path=transcript_path,
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(detection, "Find the best moments")
            requested_clips = detection.get("requested_clip_count")
            found_clips = int(detection.get("clip_count", 0) or 0)
            if requested_clips and found_clips < int(requested_clips):
                detection_detail = (
                    f"{found_clips} of {requested_clips} requested clips found"
                )
            else:
                detection_detail = (
                    f"{found_clips} clip"
                    f"{'' if found_clips == 1 else 's'} found"
                )
            self._finish_stage(
                video_id,
                stages,
                "clip_detection",
                "clip_detecting",
                detail=detection_detail,
            )
            self._set_job(video_id, "rendering", 75, "rendering")

            # Stage 6: rendering ---------------------------------------
            current_stage = "rendering"
            self._begin_stage(video_id, stages, "rendering", "rendering")
            clip_ids = self._clip_ids(video_id)
            render = self._run_task(
                "orchestration.tasks.rendering.render_clips",
                video_id=video_id,
                clip_ids=clip_ids,
                export_profile_name=str(config.get("profile") or "tiktok"),
            )
            self._check_cancelled(video_id, cancel_event)
            rendered_count = int(render.get("rendered_count") or 0)
            if rendered_count == 0:
                raise RuntimeError(
                    render.get("error")
                    or "No clips could be rendered. Check the source video and render logs."
                )
            self._finish_stage(
                video_id,
                stages,
                "rendering",
                "rendering",
                detail=(
                    f"{rendered_count} clip"
                    f"{'' if rendered_count == 1 else 's'} rendered"
                ),
            )
            self._set_job(video_id, "exporting", 94, "export")

            # Stage 7: export ------------------------------------------
            current_stage = "export"
            self._begin_stage(video_id, stages, "export", "exporting")
            export = self._run_task(
                "orchestration.tasks.export.export_clips",
                video_id=video_id,
                export_profile_name=str(config.get("profile") or "tiktok"),
                clip_ids=list(render.get("rendered_clip_ids") or clip_ids),
            )
            self._check_cancelled(video_id, cancel_event)
            self._require_success(export, "Package downloads")
            self._finish_stage(
                video_id,
                stages,
                "export",
                "exporting",
                detail=(
                    f"{export.get('export_count', rendered_count)} download"
                    f"{'' if export.get('export_count', rendered_count) == 1 else 's'} ready"
                ),
            )
            self._check_cancelled(video_id, cancel_event)

            total_ms = (time.monotonic() - start) * 1000
            if not default_job_tracker.transition(
                video_id,
                "completed",
                pipeline_duration_ms=total_ms,
            ):
                if self._job_is_cancelled(video_id):
                    raise _JobCancelled()
                raise RuntimeError("Job could not be marked completed")
            default_repository.update_job(
                video_id,
                progress=100.0,
                current_stage="completed",
                stages=stages,
                clear_error=True,
            )
            default_storage_logger.info(
                "Local pipeline completed",
                extra={
                    "video_id": video_id,
                    "duration_ms": round(total_ms, 1),
                    "clips_rendered": rendered_count,
                },
            )

        except _JobCancelled:
            self._mark_cancelled(video_id, current_stage)
        except Exception as exc:
            if cancel_event.is_set() or self._job_is_cancelled(video_id):
                self._mark_cancelled(video_id, current_stage)
            else:
                self._mark_failed(video_id, current_stage, exc)
        finally:
            SUPPRESS_AUTO_DISPATCH.reset(token)

    def _run_task(self, task_name: str, **kwargs: Any) -> dict[str, Any]:
        """Execute a Celery task synchronously in this thread."""
        task = self._resolve_task(task_name)
        result = task.apply(kwargs=kwargs, throw=False)
        payload = result.result
        if isinstance(payload, Exception):
            raise RuntimeError(str(payload))
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"{task_name} returned an unexpected result: {type(payload).__name__}"
            )
        return payload

    @staticmethod
    def _resolve_task(task_name: str) -> Any:
        if task_name.endswith(".acquisition.acquire"):
            from orchestration.tasks.acquisition import acquire_media
            return acquire_media
        if task_name.endswith(".normalization.normalise"):
            from orchestration.tasks.normalization import normalise_media
            return normalise_media
        if task_name.endswith(".transcription.transcribe"):
            from orchestration.tasks.transcription import transcribe_media
            return transcribe_media
        if task_name.endswith(".intelligence.run_pipeline"):
            from orchestration.tasks.intelligence import run_intelligence_pipeline
            return run_intelligence_pipeline
        if task_name.endswith(".clip_detection.detect"):
            from orchestration.tasks.clip_detection import detect_clips_task
            return detect_clips_task
        if task_name.endswith(".rendering.render_clips"):
            from orchestration.tasks.rendering import render_clips
            return render_clips
        if task_name.endswith(".export.export_clips"):
            from orchestration.tasks.export import export_clips
            return export_clips
        raise ValueError(f"Unknown local pipeline task: {task_name}")

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------
    def _begin_stage(
        self,
        video_id: str,
        stages: list[dict[str, Any]],
        key: str,
        status: str,
    ) -> None:
        stage_tracking.mark(stages, key, stage_tracking.STARTED)
        self._set_job(
            video_id,
            status,
            float(STAGES[_STAGE_INDEX[key]]["progress"]),
            key,
            stages=stages,
        )

    def _finish_stage(
        self,
        video_id: str,
        stages: list[dict[str, Any]],
        key: str,
        current_status: str,
        detail: str | None = None,
    ) -> None:
        stage_tracking.mark(stages, key, stage_tracking.COMPLETED, detail=detail)
        next_progress = 100.0
        if _STAGE_INDEX[key] + 1 < len(STAGES):
            next_progress = float(STAGES[_STAGE_INDEX[key] + 1]["progress"])
        default_repository.update_job(
            video_id,
            status=current_status,
            progress=next_progress,
            stages=stages,
        )

    def _set_job(
        self,
        video_id: str,
        status: str,
        progress: float,
        current_stage: str,
        stages: list[dict[str, Any]] | None = None,
    ) -> None:
        default_repository.update_job(
            video_id,
            status=status,
            progress=progress,
            current_stage=current_stage,
            stages=stages,
        )

    def _mark_failed(self, video_id: str, stage_key: str, exc: Exception) -> None:
        job = default_repository.get_job(video_id)
        stages = _loads(job.stages_json, []) if job else fresh_stages()
        stage = stage_tracking.mark(stages, stage_key, stage_tracking.FAILED, error=str(exc))
        label = str(stage.get("label", stage_key))
        raw_error = str(exc).strip()
        if raw_error.startswith(f"{label} failed:"):
            message = raw_error
        elif raw_error.startswith(f"{label}:"):
            message = f"{label} failed:{raw_error[len(label):]}"
        else:
            message = f"{label} failed: {raw_error}"
        default_repository.update_job(
            video_id,
            status="failed",
            current_stage=stage_key,
            error_message=message[:4000],
            stages=stages,
        )
        default_storage_logger.error(
            "Local pipeline failed",
            extra={
                "video_id": video_id,
                "stage": stage_key,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )

    def _mark_cancelled(self, video_id: str, stage_key: str) -> None:
        job = default_repository.get_job(video_id)
        stages = _loads(job.stages_json, []) if job else fresh_stages()
        stage_tracking.mark(stages, stage_key, stage_tracking.CANCELLED)
        default_repository.update_job(
            video_id,
            status="cancelled",
            current_stage=stage_key,
            stages=stages,
            error_message=None,
        )
        default_storage_logger.info(
            "Local pipeline cancelled",
            extra={"video_id": video_id, "stage": stage_key},
        )

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def _check_cancelled(self, video_id: str, event: threading.Event) -> None:
        if event.is_set() or self._job_is_cancelled(video_id):
            raise _JobCancelled()

    def _job_is_cancelled(self, video_id: str) -> bool:
        job = default_repository.get_job(video_id)
        return bool(job and job.status == "cancelled")

    @staticmethod
    def _require_success(payload: dict[str, Any], label: str) -> None:
        if payload.get("success") is not True:
            error = payload.get("error") or "Unknown pipeline error"
            raise RuntimeError(f"{label}: {error}")

    @staticmethod
    def _source_is_available(job: Any) -> bool:
        if job.source_type == "local":
            path = job.source_url
            return bool(path and Path(path).is_file())
        if job.source_type == "youtube":
            from services.video_acquisition.validators.url_validator import (
                classify_url,
            )
            result = classify_url(job.source_url or "")
            return bool(result.is_valid)
        return False

    @staticmethod
    def _clip_ids(video_id: str) -> list[str]:
        return [c.clip_id for c in default_repository.get_clip_candidates(video_id)]

    def _forget(self, video_id: str, future: Future[Any] | None = None) -> None:
        with self._lock:
            # A superseded future must not remove its replacement's entries.
            if future is not None and self._futures.get(video_id) is not future:
                return
            self._futures.pop(video_id, None)
            self._cancel_events.pop(video_id, None)
            if video_id in self._waiting:
                self._waiting.remove(video_id)

    def _drop(self, video_id: str) -> None:
        """Remove a never-started job from all bookkeeping (lock held)."""
        self._futures.pop(video_id, None)
        self._cancel_events.pop(video_id, None)
        if video_id in self._waiting:
            self._waiting.remove(video_id)


class _JobCancelled(Exception):
    pass


local_pipeline = LocalPipelineCoordinator()
