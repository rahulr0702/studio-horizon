"""Per-user usage ledger (B2 stage 5). Recording only: no limits are enforced.

Event types (``usage_events.kind``) and exactly when each is written:

  job_completed            1 per job, unit "job". Written in the SAME
                           transaction that sets the job's status to
                           ``completed`` (both pipeline paths go through the
                           repository). Failed or cancelled jobs never count.
  source_seconds_processed duration of the source video in seconds, unit
                           "second". Written together with job_completed, only
                           when ``media_jobs.duration_seconds`` (measured by
                           ffprobe during acquisition) is a finite number in
                           (0, 86400]. Never estimated.
  clip_rendered            1 per successfully rendered clip VERSION, unit
                           "clip". Written in the transaction that sets a clip's
                           render_status to ``ready`` with an output file.
                           Version = (clip id, edit count, profile), so a worker
                           retry or a duplicate callback for the same version is
                           not counted twice; rendering an edited clip is.
  upload_bytes             size of an accepted upload as stored on disk, unit
                           "byte". Written when the upload becomes a project.
                           Measures data received, independent of how
                           processing later ends.

Not recorded: ZIP downloads (on-demand repackaging of already-counted clips),
failed work of any kind, and anything for unowned (legacy) projects.

Idempotency: every event has a deterministic ``idempotency_key`` (unique
column) and is inserted with ``ON CONFLICT DO NOTHING`` on both SQLite and
PostgreSQL, so retries, duplicate callbacks and concurrent writers produce
exactly one row. The owner always comes from the job row, never from a request.

Events hold only ids, a kind, a number and a timestamp: no titles, filenames,
URLs, transcripts or media.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from infrastructure.database.models import ClipCandidateRecord, MediaJob, UsageEvent
from infrastructure.plans import usage_period

JOB_COMPLETED = "job_completed"
SOURCE_SECONDS = "source_seconds_processed"
CLIP_RENDERED = "clip_rendered"
UPLOAD_BYTES = "upload_bytes"

UNITS: dict[str, str] = {
    JOB_COMPLETED: "job",
    SOURCE_SECONDS: "second",
    CLIP_RENDERED: "clip",
    UPLOAD_BYTES: "byte",
}
EVENT_TYPES: tuple[str, ...] = tuple(UNITS)

MAX_SOURCE_SECONDS = 24 * 3600


def _utc(value: datetime | None) -> datetime:
    value = value or datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _insert_ignore(session: Session, values: dict[str, Any]) -> bool:
    """INSERT ... ON CONFLICT (idempotency_key) DO NOTHING. True if inserted."""
    dialect = session.get_bind().dialect.name
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    elif dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert
    else:  # pragma: no cover - only SQLite and PostgreSQL are supported
        raise RuntimeError(f"Unsupported database for usage recording: {dialect}")
    statement = (
        insert(UsageEvent)
        .values(**values)
        .on_conflict_do_nothing(index_elements=["idempotency_key"])
    )
    return (session.execute(statement).rowcount or 0) > 0


def _event(user_id: str, kind: str, quantity: float, video_id: Optional[str],
           key: str, at: datetime) -> dict[str, Any]:
    if kind not in UNITS:
        raise ValueError(f"unknown usage kind {kind!r}")
    if not math.isfinite(quantity) or quantity < 0:
        raise ValueError("usage quantity must be a finite, non-negative number")
    if len(key) > 128:
        raise ValueError("idempotency key too long")
    moment = _utc(at)
    return {
        "user_id": user_id,
        "video_id": video_id,
        "kind": kind,
        "quantity": float(quantity),
        "period": usage_period(moment),
        "idempotency_key": key,
        "created_at": moment.replace(tzinfo=None),
    }


# ── Hooks called by the repository inside its own transaction ───────────────
def record_job_completed(session: Session, job: MediaJob, at: datetime | None = None) -> int:
    """Record completion usage for ``job`` (already status=completed in session)."""
    if job is None or job.status != "completed" or not job.owner_id:
        return 0
    inserted = int(_insert_ignore(session, _event(
        job.owner_id, JOB_COMPLETED, 1, job.video_id,
        f"{JOB_COMPLETED}:{job.video_id}", at)))
    seconds = job.duration_seconds
    if (
        isinstance(seconds, (int, float))
        and math.isfinite(seconds)
        and 0 < seconds <= MAX_SOURCE_SECONDS
    ):
        inserted += int(_insert_ignore(session, _event(
            job.owner_id, SOURCE_SECONDS, float(seconds), job.video_id,
            f"{SOURCE_SECONDS}:{job.video_id}", at)))
    return inserted


def clip_version_key(clip: ClipCandidateRecord) -> str:
    try:
        edits = json.loads(clip.edits_json or "{}")
        edit_count = int(edits.get("edit_count", 0)) if isinstance(edits, dict) else 0
    except (TypeError, ValueError):
        edit_count = 0
    profile = (clip.profile or "default")[:32]
    return f"{CLIP_RENDERED}:{clip.clip_id}:v{edit_count}:{profile}"


def record_clip_rendered(session: Session, clip: ClipCandidateRecord,
                         at: datetime | None = None) -> int:
    """Record one rendered clip version (clip already ready in session)."""
    if clip is None or clip.render_status != "ready" or not clip.output_path:
        return 0
    job = session.get(MediaJob, clip.video_id)
    if job is None or not job.owner_id:
        return 0
    return int(_insert_ignore(session, _event(
        job.owner_id, CLIP_RENDERED, 1, clip.video_id, clip_version_key(clip), at)))


# ── Standalone recording and reporting ──────────────────────────────────────
@dataclass(frozen=True)
class UsageMetric:
    quantity: float
    unit: str
    event_count: int


def _empty() -> dict[str, UsageMetric]:
    return {kind: UsageMetric(0.0, UNITS[kind], 0) for kind in EVENT_TYPES}


class UsageRepository:
    def __init__(self, engine) -> None:
        self._sessions = sessionmaker(bind=engine, expire_on_commit=False)

    def record_upload(self, video_id: str, size_bytes: int, at: datetime | None = None) -> bool:
        """Record an accepted upload for the job's real owner (never a caller id)."""
        if size_bytes is None or size_bytes <= 0:
            return False
        with self._sessions() as session:
            job = session.get(MediaJob, video_id)
            if job is None or not job.owner_id:
                return False
            inserted = _insert_ignore(session, _event(
                job.owner_id, UPLOAD_BYTES, int(size_bytes), video_id,
                f"{UPLOAD_BYTES}:{video_id}", at))
            session.commit()
            return inserted

    def _totals(self, session: Session, user_id: str, period: str | None) -> dict[str, UsageMetric]:
        query = (
            select(UsageEvent.kind, func.sum(UsageEvent.quantity), func.count())
            .where(UsageEvent.user_id == user_id)
            .group_by(UsageEvent.kind)
        )
        if period is not None:
            query = query.where(UsageEvent.period == period)
        totals = _empty()
        for kind, quantity, count in session.execute(query).all():
            if kind in totals:
                totals[kind] = UsageMetric(float(quantity or 0.0), UNITS[kind], int(count))
        return totals

    def summary(self, user_id: str, now: datetime | None = None) -> dict[str, Any]:
        """Usage for one user: current UTC calendar month and all time."""
        moment = _utc(now)
        period = usage_period(moment)
        start = moment.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        end = (start.replace(year=start.year + 1, month=1) if start.month == 12
               else start.replace(month=start.month + 1))
        with self._sessions() as session:
            return {
                "period": {"key": period, "start": start, "end": end},
                "current_period": self._totals(session, user_id, period),
                "all_time": self._totals(session, user_id, None),
            }
