"""
infrastructure/database/models.py

SQLAlchemy ORM models for the STUDIO-Horizon infrastructure.

Designed for:
  - SQLite (development, single-node)
  - PostgreSQL (production, distributed, async-compatible)

Each model represents a persistent entity in the media processing pipeline.
All tables use UUID primary keys and track creation/update timestamps.

Entities:
  - MediaJob: One pipeline processing run per source URL/file.
  - ArtifactRecord: One file produced by the pipeline.
  - ClipCandidateRecord: One clip candidate from clip detection.
  - ExportRecord: One export operation (future: rendered clips, GIFs, etc.).
  - CacheEntryRecord: Persistent cache entries for cross-session reuse.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


# ── MediaJob ────────────────────────────────────────────────────────────

class MediaJob(Base):
    """
    One pipeline processing run.

    A job is created for each unique source URL or local file.
    The video_id is deterministic (SHA-256 of normalized URL or file header),
    ensuring idempotent re-runs.
    """

    __tablename__ = "media_jobs"

    video_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True
    )
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_type: Mapped[str] = mapped_column(
        String(32), default="youtube", index=True
    )
    content_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    # Lifecycle
    status: Mapped[str] = mapped_column(
        String(32), default="queued", index=True
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    was_normalized: Mapped[bool] = mapped_column(default=False)

    # Metrics
    duration_seconds: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    pipeline_duration_ms: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    file_size_bytes: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    # Relationships
    artifacts: Mapped[list["ArtifactRecord"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )
    clip_candidates: Mapped[list["ClipCandidateRecord"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        return (
            f"<MediaJob video_id={self.video_id[:12]}... "
            f"status={self.status} source={self.source_type}>"
        )


# ── ArtifactRecord ──────────────────────────────────────────────────────

class ArtifactRecord(Base):
    """
    One file artifact produced by the pipeline.

    Tracks every file written: raw media, normalized video, audio,
    transcripts, thumbnails, clip candidates, exports.
    """

    __tablename__ = "artifact_records"

    artifact_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("media_jobs.video_id"), index=True
    )
    artifact_type: Mapped[str] = mapped_column(
        String(64), index=True
    )
    file_path: Mapped[str] = mapped_column(Text)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )
    sha256_hash: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    mime_type: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    storage_class: Mapped[str] = mapped_column(
        String(32), default="local"
    )  # local, s3, gcs, etc.
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow
    )

    # Relationship
    job: Mapped["MediaJob"] = relationship(back_populates="artifacts")

    def __repr__(self) -> str:
        return (
            f"<ArtifactRecord type={self.artifact_type} "
            f"video_id={self.video_id[:12]}... "
            f"size={self.file_size_bytes}>"
        )


# ── ClipCandidateRecord ─────────────────────────────────────────────────

class ClipCandidateRecord(Base):
    """
    One clip candidate from the clip detection engine.

    Stored persistently so that ranking, export, and analytics can be
    performed without re-running clip detection.
    """

    __tablename__ = "clip_candidate_records"

    clip_id: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("media_jobs.video_id"), index=True
    )
    job_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    # Clip properties
    rank: Mapped[int] = mapped_column(Integer, default=0)
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    engagement_score: Mapped[float] = mapped_column(Float, default=0.0)
    transcript_excerpt: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    duration_seconds: Mapped[float] = mapped_column(Float, default=0.0)

    # JSON-encoded metadata (serialisable for queue/API handoff)
    reasons: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ranking_metadata: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )
    segment_indices: Mapped[Optional[str]] = mapped_column(
        Text, nullable=True
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, index=True
    )

    # Relationship
    job: Mapped["MediaJob"] = relationship(back_populates="clip_candidates")

    def __repr__(self) -> str:
        return (
            f"<ClipCandidateRecord clip_id={self.clip_id[:12]}... "
            f"rank={self.rank} score={self.engagement_score:.3f}>"
        )


# ── ExportRecord (future) ───────────────────────────────────────────────

class ExportRecord(Base):
    """
    One export operation (rendered clip, GIF, highlights reel, etc.).

    Currently reserved for future rendering infrastructure.
    """

    __tablename__ = "export_records"

    export_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("media_jobs.video_id"), index=True
    )
    clip_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    export_type: Mapped[str] = mapped_column(
        String(32), default="clip_mp4"
    )
    file_path: Mapped[str] = mapped_column(Text)
    file_size_bytes: Mapped[Optional[int]] = mapped_column(
        BigInteger, nullable=True
    )
    duration_seconds: Mapped[Optional[float]] = mapped_column(
        Float, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow
    )

    def __repr__(self) -> str:
        return (
            f"<ExportRecord type={self.export_type} "
            f"video_id={self.video_id[:12]}...>"
        )


# ── CacheEntryRecord ────────────────────────────────────────────────────

class CacheEntryRecord(Base):
    """
    Persistent cache entries for cross-session artifact reuse.

    Maps fingerprints to video_ids so the cache survives process restarts.
    """

    __tablename__ = "cache_entries"

    fingerprint: Mapped[str] = mapped_column(
        String(64), primary_key=True, index=True
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("media_jobs.video_id"), index=True
    )
    fingerprint_type: Mapped[str] = mapped_column(
        String(32), default="url", index=True
    )  # "url", "content"
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow
    )
    accessed_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )
    access_count: Mapped[int] = mapped_column(Integer, default=0)

    def __repr__(self) -> str:
        return (
            f"<CacheEntryRecord fp={self.fingerprint[:16]}... "
            f"video_id={self.video_id[:12]}...>"
        )


# ── Engine Factory ──────────────────────────────────────────────────────

def create_db_engine(database_url: str, echo: bool = False):
    """
    Create a SQLAlchemy engine from a database URL.

    Supports both SQLite and PostgreSQL. Additional configuration
    (pool size, etc.) can be passed via kwargs.
    """
    return create_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
    )


def init_db(engine) -> None:
    """Create all tables. Safe to call multiple times (IF NOT EXISTS)."""
    Base.metadata.create_all(engine)
