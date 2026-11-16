"""
infrastructure/database/repository.py

Data access layer for infrastructure persistence.

Provides CRUD operations for all database entities. Uses SQLAlchemy
sessions and supports both SQLite and PostgreSQL.

Design:
  - Repository pattern — isolates database access from business logic.
  - Context manager for session lifecycle.
  - All write operations log through StorageLogger.
  - Returns domain objects, not ORM instances, for clean separation.

Future:
  - Async repository for FastAPI integration.
  - Batch operations for worker queues.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import create_engine, delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from infrastructure.usage import record_clip_rendered, record_job_completed

from .models import (
    ArtifactRecord,
    Base,
    CacheEntryRecord,
    ClipCandidateRecord,
    ExportRecord,
    GraphLayerRecord,
    MediaJob,
    create_db_engine,
    init_db,
)


class Repository:
    """
    Data access layer for all infrastructure entities.

    Thread-safe via SQLAlchemy session isolation. Each public method
    creates/destroys its own session unless a session is passed in.

    Usage:
        repo = Repository()
        job = repo.create_job("abc123", "youtube", "https://...")
        job = repo.update_job_status("abc123", "completed")
    """

    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        logger: StorageLogger = default_storage_logger,
        engine=None,
    ) -> None:
        self._config = config
        self._logger = logger

        if engine is not None:
            self._engine = engine
        else:
            if config.DATABASE_URL.startswith("sqlite:///"):
                db_path = Path(
                    config.DATABASE_URL[len("sqlite:///") :]
                ).expanduser()
                db_path.parent.mkdir(parents=True, exist_ok=True)
            self._engine = create_db_engine(
                config.DATABASE_URL,
                echo=config.DATABASE_ECHO,
            )

        # Initialize tables on first use (idempotent — safe for all backends)
        init_db(self._engine)

        self._session_factory = sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
        )

    # ── Session management ───────────────────────────────────────────

    def _session(self) -> Session:
        """Create a new session for the current operation."""
        return self._session_factory()

    # ── MediaJob CRUD ────────────────────────────────────────────────

    def create_job(
        self,
        video_id: str,
        source_type: str,
        source_url: Optional[str] = None,
        content_hash: Optional[str] = None,
        status: str = "queued",
        title: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
        stages: Optional[list[dict[str, Any]]] = None,
        owner_id: Optional[str] = None,
    ) -> MediaJob:
        """Create a new MediaJob record.

        ``owner_id`` is set only here (and by operator claim tooling); no
        update path can change it.
        """
        with self._session() as session:
            job = MediaJob(
                video_id=video_id,
                owner_id=owner_id,
                source_type=source_type,
                source_url=source_url,
                content_hash=content_hash,
                status=status,
                title=title,
                config_json=json.dumps(config or {}),
                stages_json=json.dumps(stages or []),
                progress=0.0,
            )
            session.add(job)
            session.commit()

            self._logger.job_created(
                video_id=video_id,
                source_type=source_type,
                source_url=source_url,
            )

            return job

    def get_job(self, video_id: str) -> Optional[MediaJob]:
        """Get a MediaJob by video_id."""
        with self._session() as session:
            return session.get(MediaJob, video_id)

    def update_job(
        self,
        video_id: str,
        *,
        status: Optional[str] = None,
        error_message: Optional[str] = None,
        title: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
        stages: Optional[list[dict[str, Any]]] = None,
        progress: Optional[float] = None,
        current_stage: Optional[str] = None,
        thumbnail_path: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        was_normalized: Optional[bool] = None,
        archived: Optional[bool] = None,
        clear_error: bool = False,
    ) -> Optional[MediaJob]:
        """Update arbitrary job fields in one transaction.

        Only fields that are not ``None`` are written, except ``clear_error``
        which explicitly resets the error message.
        """
        with self._session() as session:
            job = session.get(MediaJob, video_id)
            if job is None:
                return None

            if status is not None:
                job.status = status
            if clear_error:
                job.error_message = None
            if error_message is not None:
                job.error_message = error_message
            if title is not None:
                job.title = title
            if config is not None:
                job.config_json = json.dumps(config)
            if stages is not None:
                job.stages_json = json.dumps(stages)
            if progress is not None:
                job.progress = max(0.0, min(100.0, float(progress)))
            if current_stage is not None:
                job.current_stage = current_stage
            if thumbnail_path is not None:
                job.thumbnail_path = thumbnail_path
            if duration_seconds is not None:
                job.duration_seconds = duration_seconds
            if was_normalized is not None:
                job.was_normalized = was_normalized
            if archived is not None:
                job.archived = bool(archived)

            job.updated_at = datetime.now(timezone.utc)
            if status == "completed":
                # Usage is written in the same transaction as the outcome.
                record_job_completed(session, job)
            session.commit()
            return job

    def update_job_if_config(self, video_id: str, expected_config_json: Optional[str],
                             *, reset_renders: bool = False, **fields: Any) -> bool:
        """Compare-and-set ``update_job``: one atomic UPDATE that applies only
        while ``config_json`` still equals ``expected_config_json``. Every retry
        rewrites the config (attempt history), so a stale retry changes nothing
        once a newer one has written. Supports status, progress, current_stage,
        error_message, config, stages and clear_error. ``reset_renders`` marks
        the job's clips for a fresh render in the same transaction, only if
        the job update applied."""
        values: dict[str, Any] = {"updated_at": datetime.now(timezone.utc)}
        if fields.pop("clear_error", False):
            values["error_message"] = None
        for key, value in fields.items():
            if key in ("config", "stages"):
                key, value = f"{key}_json", json.dumps(value)
            values[key] = value
        with self._session() as session:
            result = session.execute(
                update(MediaJob)
                .where(MediaJob.video_id == video_id,
                       MediaJob.config_json == expected_config_json)
                .values(**values)
            )
            applied = result.rowcount == 1
            if applied and reset_renders:
                session.execute(
                    update(ClipCandidateRecord)
                    .where(ClipCandidateRecord.video_id == video_id)
                    .values(render_status="pending", render_error=None,
                            updated_at=values["updated_at"])
                )
            session.commit()
            return applied

    def update_clip_edits_if(self, clip_id: str, expected_edits_json: Optional[str],
                             edits: dict[str, Any], *, mark_stale: bool = True) -> bool:
        """Compare-and-set a clip's ``edits_json``: applies only while it still
        equals ``expected_edits_json`` (concurrent editor saves cannot silently
        overwrite each other). Marks the clip for re-render when it applies."""
        values: dict[str, Any] = {
            "edits_json": json.dumps(edits),
            "updated_at": datetime.now(timezone.utc),
        }
        if mark_stale:
            values.update(render_status="stale", output_path=None, render_error=None)
        condition = (
            ClipCandidateRecord.edits_json.is_(None)
            if expected_edits_json is None
            else ClipCandidateRecord.edits_json == expected_edits_json
        )
        with self._session() as session:
            result = session.execute(
                update(ClipCandidateRecord)
                .where(ClipCandidateRecord.clip_id == clip_id, condition)
                .values(**values)
            )
            session.commit()
            return result.rowcount == 1

    def count_jobs(
        self,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        include_archived: bool = False,
    ) -> int:
        """Count jobs with optional filters."""
        with self._session() as session:
            query = select(MediaJob)
            if status is not None:
                query = query.where(MediaJob.status == status)
            if source_type is not None:
                query = query.where(MediaJob.source_type == source_type)
            if not include_archived:
                query = query.where(MediaJob.archived.is_(False))
            return len(list(session.scalars(query).all()))

    def update_job_status(
        self,
        video_id: str,
        status: str,
        error_message: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        pipeline_duration_ms: Optional[float] = None,
        was_normalized: Optional[bool] = None,
        file_size_bytes: Optional[int] = None,
        *,
        guard_cancelled: bool = False,
    ) -> Optional[MediaJob]:
        """Update a MediaJob's status and optional fields.

        When ``guard_cancelled`` is true, the status write is conditional and
        atomic: it only succeeds while the persisted job is not cancelled.
        This prevents an in-flight worker from overwriting a cancellation that
        committed first.
        """
        with self._session() as session:
            if guard_cancelled:
                result = session.execute(
                    update(MediaJob)
                    .where(
                        MediaJob.video_id == video_id,
                        MediaJob.status != "cancelled",
                    )
                    .values(
                        status=status,
                        updated_at=datetime.now(timezone.utc),
                    )
                    .execution_options(synchronize_session=False)
                )
                if not result.rowcount:
                    session.rollback()
                    return None
                job = session.get(MediaJob, video_id)
                if job is None:
                    session.rollback()
                    return None
            else:
                job = session.get(MediaJob, video_id)
                if job is None:
                    return None
                job.status = status
                job.updated_at = datetime.now(timezone.utc)

            if error_message is not None:
                job.error_message = error_message
            if duration_seconds is not None:
                job.duration_seconds = duration_seconds
            if pipeline_duration_ms is not None:
                job.pipeline_duration_ms = pipeline_duration_ms
            if was_normalized is not None:
                job.was_normalized = was_normalized
            if file_size_bytes is not None:
                job.file_size_bytes = file_size_bytes
            if status == "completed":
                # Same transaction as the status change: both or neither.
                record_job_completed(session, job)

            session.commit()

            self._logger.job_updated(
                video_id=video_id,
                status=status,
                error=error_message,
            )

            return job

    def list_jobs(
        self,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[MediaJob]:
        """List MediaJobs with optional filters, newest first."""
        with self._session() as session:
            query = select(MediaJob).order_by(MediaJob.created_at.desc())

            if status is not None:
                query = query.where(MediaJob.status == status)
            if source_type is not None:
                query = query.where(MediaJob.source_type == source_type)
            if not include_archived:
                query = query.where(MediaJob.archived.is_(False))

            query = query.offset(offset).limit(limit)
            return list(session.scalars(query).all())

    # ── Owner-scoped reads (used by every API route) ─────────────────
    # Ownership is part of the WHERE clause, so a foreign or unowned row is
    # indistinguishable from a missing one. Unowned (legacy, owner_id NULL)
    # projects never match any account.

    def get_owned_job(self, video_id: str, owner_id: str) -> Optional[MediaJob]:
        if not video_id or not owner_id:
            return None
        with self._session() as session:
            return session.scalars(
                select(MediaJob).where(
                    MediaJob.video_id == video_id, MediaJob.owner_id == owner_id
                )
            ).first()

    def get_owned_clip(
        self, clip_id: str, owner_id: str
    ) -> Optional[ClipCandidateRecord]:
        """A clip, only if its PARENT JOB belongs to ``owner_id``."""
        if not clip_id or not owner_id:
            return None
        with self._session() as session:
            return session.scalars(
                select(ClipCandidateRecord)
                .join(MediaJob, MediaJob.video_id == ClipCandidateRecord.video_id)
                .where(
                    ClipCandidateRecord.clip_id == clip_id,
                    MediaJob.owner_id == owner_id,
                )
            ).first()

    def _owner_query(self, model_query, owner_id, status, source_type, include_archived):
        query = model_query.where(MediaJob.owner_id == owner_id)
        if status is not None:
            query = query.where(MediaJob.status == status)
        if source_type is not None:
            query = query.where(MediaJob.source_type == source_type)
        if not include_archived:
            query = query.where(MediaJob.archived.is_(False))
        return query

    def list_jobs_for_owner(
        self,
        owner_id: str,
        *,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        include_archived: bool = False,
    ) -> list[MediaJob]:
        if not owner_id:
            return []
        with self._session() as session:
            query = self._owner_query(
                select(MediaJob), owner_id, status, source_type, include_archived
            ).order_by(MediaJob.created_at.desc()).offset(offset).limit(limit)
            return list(session.scalars(query).all())

    def count_jobs_for_owner(
        self,
        owner_id: str,
        *,
        status: Optional[str] = None,
        source_type: Optional[str] = None,
        include_archived: bool = False,
    ) -> int:
        if not owner_id:
            return 0
        with self._session() as session:
            query = self._owner_query(
                select(func.count()).select_from(MediaJob),
                owner_id, status, source_type, include_archived,
            )
            return int(session.scalar(query) or 0)

    def delete_job(self, video_id: str) -> bool:
        """Delete a MediaJob and all related records.

        Artifacts and clip candidates cascade through the ORM relationship.
        Graph layers, exports and cache entries have no relationship, so they
        are removed explicitly first; otherwise enforced foreign keys
        (PostgreSQL always, SQLite since B2) would reject the delete.
        Usage events keep their history (``video_id`` is set NULL by the FK).
        """
        with self._session() as session:
            job = session.get(MediaJob, video_id)
            if job is None:
                return False
            for model in (GraphLayerRecord, ExportRecord, CacheEntryRecord):
                session.query(model).filter(model.video_id == video_id).delete(
                    synchronize_session=False
                )
            session.delete(job)
            session.commit()
            self._logger.job_deleted(video_id=video_id)
            return True

    # ── ArtifactRecord CRUD ──────────────────────────────────────────

    def register_artifact(
        self,
        video_id: str,
        artifact_type: str,
        file_path: str,
        file_size_bytes: Optional[int] = None,
        sha256_hash: Optional[str] = None,
        mime_type: Optional[str] = None,
        storage_class: str = "local",
    ) -> ArtifactRecord:
        """Register an artifact, de-duplicating identical paths.

        Retries and re-renders legitimately rewrite the same output path.
        Keeping one row per (video, type, path) prevents artifact counts from
        inflating every time a user re-renders a clip.
        """
        with self._session() as session:
            record = (
                session.query(ArtifactRecord)
                .filter(
                    ArtifactRecord.video_id == video_id,
                    ArtifactRecord.artifact_type == artifact_type,
                    ArtifactRecord.file_path == file_path,
                )
                .first()
            )
            if record is not None:
                if file_size_bytes is not None:
                    record.file_size_bytes = file_size_bytes
                if sha256_hash is not None:
                    record.sha256_hash = sha256_hash
                if mime_type is not None:
                    record.mime_type = mime_type
                session.commit()
                return record

            record = ArtifactRecord(
                video_id=video_id,
                artifact_type=artifact_type,
                file_path=file_path,
                file_size_bytes=file_size_bytes,
                sha256_hash=sha256_hash,
                mime_type=mime_type,
                storage_class=storage_class,
            )
            session.add(record)
            session.commit()

            self._logger.artifact_registered(
                video_id=video_id,
                artifact_type=artifact_type,
                file_path=file_path,
                size_bytes=file_size_bytes,
            )

            return record

    def get_artifacts(
        self,
        video_id: str,
        artifact_type: Optional[str] = None,
    ) -> list[ArtifactRecord]:
        """List artifacts for a video, optionally filtered by type."""
        with self._session() as session:
            query = select(ArtifactRecord).where(
                ArtifactRecord.video_id == video_id
            )
            if artifact_type is not None:
                query = query.where(
                    ArtifactRecord.artifact_type == artifact_type
                )
            return list(session.scalars(query).all())

    # ── ClipCandidateRecord CRUD ─────────────────────────────────────

    @staticmethod
    def _clip_record_from_dict(
        video_id: str,
        clip_data: dict[str, Any],
        job_id: Optional[str] = None,
    ) -> ClipCandidateRecord:
        """Build one ORM clip record from the production clip contract."""
        start_time = float(clip_data.get("start_time", 0.0))
        end_time = float(clip_data.get("end_time", 0.0))
        return ClipCandidateRecord(
            clip_id=clip_data.get("clip_id", ""),
            video_id=video_id,
            job_id=job_id,
            rank=clip_data.get("rank", 0),
            start_time=start_time,
            end_time=end_time,
            engagement_score=clip_data.get("engagement_score", 0.0),
            transcript_excerpt=clip_data.get("transcript_excerpt", ""),
            duration_seconds=end_time - start_time,
            reasons=json.dumps(clip_data.get("reasons", [])),
            ranking_metadata=json.dumps(
                clip_data.get("ranking_metadata", {})
            ),
            segment_indices=json.dumps(
                clip_data.get("segment_indices", [])
            ),
            caption_text=clip_data.get("caption_text")
            or clip_data.get("transcript_excerpt", ""),
            caption_style=clip_data.get("caption_style"),
            profile=clip_data.get("profile"),
            render_status=clip_data.get("render_status", "pending"),
        )

    def save_clip_candidates(
        self,
        video_id: str,
        clips: list[dict[str, Any]],
        job_id: Optional[str] = None,
    ) -> int:
        """Bulk-save clip candidates. Returns count saved."""
        with self._session() as session:
            count = 0
            for clip_data in clips:
                session.add(
                    self._clip_record_from_dict(
                        video_id, clip_data, job_id=job_id
                    )
                )
                count += 1

            session.commit()
            self._logger.clips_saved(
                video_id=video_id, count=count
            )
            return count

    def replace_clip_candidates(
        self,
        video_id: str,
        clips: list[dict[str, Any]],
        job_id: Optional[str] = None,
    ) -> int:
        """Atomically replace all clip candidates for a video.

        The delete and insert happen in one transaction. If any record fails
        validation or persistence, the previous clip set is preserved instead
        of being lost between a separate delete and save.
        """
        with self._session() as session:
            session.query(ClipCandidateRecord).filter(
                ClipCandidateRecord.video_id == video_id
            ).delete(synchronize_session=False)
            for clip_data in clips:
                session.add(
                    self._clip_record_from_dict(
                        video_id, clip_data, job_id=job_id
                    )
                )
            session.commit()
            self._logger.clips_saved(video_id=video_id, count=len(clips))
            return len(clips)

    def delete_clip_candidates(self, video_id: str) -> int:
        """Delete all clip candidates for a video (used by retries)."""
        with self._session() as session:
            deleted = (
                session.query(ClipCandidateRecord)
                .filter(ClipCandidateRecord.video_id == video_id)
                .delete()
            )
            session.commit()
            return deleted

    def get_clip(self, clip_id: str) -> Optional[ClipCandidateRecord]:
        """Get one clip candidate by clip_id."""
        with self._session() as session:
            return session.get(ClipCandidateRecord, clip_id)

    def reset_clip_renders(self, video_id: str) -> int:
        """Mark every clip in a job as needing a fresh render."""
        with self._session() as session:
            clips = (
                session.query(ClipCandidateRecord)
                .filter(ClipCandidateRecord.video_id == video_id)
                .all()
            )
            for clip in clips:
                clip.render_status = "pending"
                clip.render_error = None
                clip.updated_at = datetime.now(timezone.utc)
            session.commit()
            return len(clips)

    def update_clip(
        self,
        clip_id: str,
        *,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        transcript_excerpt: Optional[str] = None,
        caption_text: Optional[str] = None,
        caption_style: Optional[str] = None,
        profile: Optional[str] = None,
        edits: Optional[dict[str, Any]] = None,
        render_status: Optional[str] = None,
        output_path: Optional[str] = None,
        render_error: Optional[str] = None,
        rendered_at: Optional[datetime] = None,
        clear_render_error: bool = False,
        clear_output: bool = False,
    ) -> Optional[ClipCandidateRecord]:
        """Update an editable clip's persisted state."""
        with self._session() as session:
            clip = session.get(ClipCandidateRecord, clip_id)
            if clip is None:
                return None

            if start_time is not None:
                clip.start_time = float(start_time)
            if end_time is not None:
                clip.end_time = float(end_time)
            if start_time is not None or end_time is not None:
                clip.duration_seconds = max(
                    0.0, float(clip.end_time) - float(clip.start_time)
                )
            if transcript_excerpt is not None:
                clip.transcript_excerpt = transcript_excerpt
            if caption_text is not None:
                clip.caption_text = caption_text
            if caption_style is not None:
                clip.caption_style = caption_style
            if profile is not None:
                clip.profile = profile
            if edits is not None:
                clip.edits_json = json.dumps(edits)
            if render_status is not None:
                clip.render_status = render_status
            if clear_output:
                clip.output_path = None
            elif output_path is not None:
                clip.output_path = output_path
            if clear_render_error:
                clip.render_error = None
            if render_error is not None:
                clip.render_error = render_error
            if rendered_at is not None:
                clip.rendered_at = rendered_at

            clip.updated_at = datetime.now(timezone.utc)
            if render_status == "ready":
                record_clip_rendered(session, clip)
            session.commit()
            return clip

    def get_clip_candidates(
        self,
        video_id: str,
        limit: int = 50,
    ) -> list[ClipCandidateRecord]:
        """Get clip candidates for a video, ordered by rank."""
        with self._session() as session:
            query = (
                select(ClipCandidateRecord)
                .where(ClipCandidateRecord.video_id == video_id)
                .order_by(ClipCandidateRecord.rank)
                .limit(limit)
            )
            return list(session.scalars(query).all())

    def count_clip_candidates(
        self,
        video_id: str,
        render_status: Optional[str] = None,
    ) -> int:
        """Count clip candidates for a video, optionally by render status."""
        with self._session() as session:
            query = select(ClipCandidateRecord).where(
                ClipCandidateRecord.video_id == video_id
            )
            if render_status is not None:
                query = query.where(
                    ClipCandidateRecord.render_status == render_status
                )
            return len(list(session.scalars(query).all()))

    def count_artifacts(self, video_id: str) -> int:
        """Count registered artifacts for a video."""
        with self._session() as session:
            query = select(ArtifactRecord).where(
                ArtifactRecord.video_id == video_id
            )
            return len(list(session.scalars(query).all()))

    # ── CacheEntry CRUD ──────────────────────────────────────────────

    def get_cache_entry(
        self, fingerprint: str
    ) -> Optional[CacheEntryRecord]:
        """Look up a cache entry by fingerprint."""
        with self._session() as session:
            return session.get(CacheEntryRecord, fingerprint)

    def upsert_cache_entry(
        self,
        fingerprint: str,
        video_id: str,
        fingerprint_type: str = "url",
    ) -> CacheEntryRecord:
        """Create or update a cache entry."""
        with self._session() as session:
            existing = session.get(CacheEntryRecord, fingerprint)
            now = datetime.now(timezone.utc)

            if existing is not None:
                existing.video_id = video_id
                existing.fingerprint_type = fingerprint_type
                existing.accessed_at = now
                existing.access_count = existing.access_count + 1
            else:
                existing = CacheEntryRecord(
                    fingerprint=fingerprint,
                    video_id=video_id,
                    fingerprint_type=fingerprint_type,
                )
                session.add(existing)

            session.commit()
            return existing

    def delete_cache_entry(self, fingerprint: str) -> bool:
        """Delete a cache entry by fingerprint. Returns True if deleted."""
        with self._session() as session:
            entry = session.get(CacheEntryRecord, fingerprint)
            if entry is not None:
                session.delete(entry)
                session.commit()
                return True
            return False

    # ── Graph Layer Record CRUD ──────────────────────────────────────

    def save_graph_layer(
        self,
        video_id: str,
        layer_name: str,
        data: str,
        schema_version: int = 1,
        producer: str | None = None,
        consumer: str | None = None,
        population_stage: str | None = None,
    ) -> GraphLayerRecord:
        """Upsert a graph intelligence layer."""
        with self._session() as session:
            existing = (
                session.query(GraphLayerRecord)
                .filter(
                    GraphLayerRecord.video_id == video_id,
                    GraphLayerRecord.layer_name == layer_name,
                )
                .first()
            )
            now = datetime.now(timezone.utc)

            if existing is not None:
                existing.data = data
                existing.schema_version = schema_version
                if producer is not None:
                    existing.producer = producer
                if consumer is not None:
                    existing.consumer = consumer
                if population_stage is not None:
                    existing.population_stage = population_stage
                existing.updated_at = now
                record = existing
            else:
                record = GraphLayerRecord(
                    video_id=video_id,
                    layer_name=layer_name,
                    data=data,
                    schema_version=schema_version,
                    producer=producer,
                    consumer=consumer,
                    population_stage=population_stage,
                )
                session.add(record)

            session.commit()
            return record

    def get_graph_layer(
        self,
        video_id: str,
        layer_name: str,
    ) -> GraphLayerRecord | None:
        """Get a graph layer record by video_id and layer_name."""
        with self._session() as session:
            return (
                session.query(GraphLayerRecord)
                .filter(
                    GraphLayerRecord.video_id == video_id,
                    GraphLayerRecord.layer_name == layer_name,
                )
                .first()
            )

    def graph_layer_exists(
        self,
        video_id: str,
        layer_name: str,
    ) -> bool:
        """Check if a graph layer record exists."""
        with self._session() as session:
            return (
                session.query(GraphLayerRecord.id)
                .filter(
                    GraphLayerRecord.video_id == video_id,
                    GraphLayerRecord.layer_name == layer_name,
                )
                .first()
                is not None
            )

    def delete_graph_layer(self, video_id: str, layer_name: str) -> bool:
        """Delete one named graph layer for a video. Returns True if deleted."""
        with self._session() as session:
            deleted = (
                session.query(GraphLayerRecord)
                .filter(
                    GraphLayerRecord.video_id == video_id,
                    GraphLayerRecord.layer_name == layer_name,
                )
                .delete(synchronize_session=False)
            )
            session.commit()
            return deleted > 0

    def delete_graph(self, video_id: str) -> int:
        """Delete all graph layer records for a video. Returns count."""
        with self._session() as session:
            deleted = (
                session.query(GraphLayerRecord)
                .filter(GraphLayerRecord.video_id == video_id)
                .delete()
            )
            session.commit()
            return deleted

    # ── Health ───────────────────────────────────────────────────────

    def check_connection(self) -> bool:
        """Verify database connectivity. Returns True if reachable."""
        try:
            with self._session() as session:
                session.execute(select(1))
            return True
        except Exception:
            return False

    @property
    def engine_url(self) -> str:
        return str(self._engine.url)

    @property
    def engine(self):
        """The shared SQLAlchemy engine (used by the account/session stores)."""
        return self._engine


# Module-level default instance
default_repository = Repository()
