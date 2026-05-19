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

from sqlalchemy import create_engine, select, update, delete
from sqlalchemy.orm import Session, sessionmaker

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from .models import (
    ArtifactRecord,
    Base,
    CacheEntryRecord,
    ClipCandidateRecord,
    ExportRecord,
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
            self._engine = create_db_engine(
                config.DATABASE_URL,
                echo=config.DATABASE_ECHO,
            )

        # Initialize tables if using embedded SQLite
        if "sqlite" in config.DATABASE_URL:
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
    ) -> MediaJob:
        """Create a new MediaJob record."""
        with self._session() as session:
            job = MediaJob(
                video_id=video_id,
                source_type=source_type,
                source_url=source_url,
                content_hash=content_hash,
                status=status,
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

    def update_job_status(
        self,
        video_id: str,
        status: str,
        error_message: Optional[str] = None,
        duration_seconds: Optional[float] = None,
        pipeline_duration_ms: Optional[float] = None,
        was_normalized: Optional[bool] = None,
        file_size_bytes: Optional[int] = None,
    ) -> Optional[MediaJob]:
        """Update a MediaJob's status and optional fields."""
        with self._session() as session:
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
    ) -> list[MediaJob]:
        """List MediaJobs with optional filters."""
        with self._session() as session:
            query = select(MediaJob).order_by(MediaJob.created_at.desc())

            if status is not None:
                query = query.where(MediaJob.status == status)
            if source_type is not None:
                query = query.where(MediaJob.source_type == source_type)

            query = query.offset(offset).limit(limit)
            return list(session.scalars(query).all())

    def delete_job(self, video_id: str) -> bool:
        """Delete a MediaJob and all related records (cascaded)."""
        with self._session() as session:
            job = session.get(MediaJob, video_id)
            if job is None:
                return False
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
        """Register a new artifact in the database."""
        with self._session() as session:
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
                record = ClipCandidateRecord(
                    clip_id=clip_data.get("clip_id", ""),
                    video_id=video_id,
                    job_id=job_id,
                    rank=clip_data.get("rank", 0),
                    start_time=clip_data.get("start_time", 0.0),
                    end_time=clip_data.get("end_time", 0.0),
                    engagement_score=clip_data.get("engagement_score", 0.0),
                    transcript_excerpt=clip_data.get("transcript_excerpt", ""),
                    duration_seconds=(
                        clip_data.get("end_time", 0.0)
                        - clip_data.get("start_time", 0.0)
                    ),
                    reasons=json.dumps(clip_data.get("reasons", [])),
                    ranking_metadata=json.dumps(
                        clip_data.get("ranking_metadata", {})
                    ),
                    segment_indices=json.dumps(
                        clip_data.get("segment_indices", [])
                    ),
                )
                session.add(record)
                count += 1

            session.commit()
            self._logger.clips_saved(
                video_id=video_id, count=count
            )
            return count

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


# Module-level default instance
default_repository = Repository()
