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
  - User / UserSession / UsageEvent: accounts, login sessions, usage ledger.
"""

from __future__ import annotations

import os
import uuid
import weakref
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    CheckConstraint,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    false,
    inspect,
    text,
    true,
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
    __table_args__ = (
        # Owner-scoped dashboard listing, newest first.
        Index("ix_media_jobs_owner_created", "owner_id", "created_at"),
    )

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
    title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    # NULL = legacy/unclaimed project, visible to no account until claimed by
    # an operator. RESTRICT: an account cannot be deleted while it still owns
    # projects (their media files must be removed first).
    owner_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey(
            "users.id", name="fk_media_jobs_owner_id_users", ondelete="RESTRICT"
        ),
        nullable=True,
    )
    thumbnail_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Processing configuration and live progress (JSON-encoded for portability)
    config_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    stages_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    current_stage: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # Lifecycle
    status: Mapped[str] = mapped_column(
        String(32), default="queued", index=True
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    was_normalized: Mapped[bool] = mapped_column(default=False)
    archived: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="0", index=True
    )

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

    # User edits and rendered output
    caption_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    caption_style: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    profile: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    edits_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    render_status: Mapped[str] = mapped_column(
        String(32), default="pending", index=True
    )
    render_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    rendered_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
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


# ── GraphLayerRecord ────────────────────────────────────────────────────

class GraphLayerRecord(Base):
    """
    One layer of the Video Intelligence Graph, persisted as JSON.

    Stores the output of any intelligence module (segment, topic, speaker,
    scene, emotion, story, features, structure, etc.) as JSON with schema
    versioning. One row per (video_id, layer_name) — upsert semantics.
    """

    __tablename__ = "graph_layer_records"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid
    )
    video_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("media_jobs.video_id"), index=True
    )
    layer_name: Mapped[str] = mapped_column(
        String(64), index=True
    )
    data: Mapped[str] = mapped_column(Text)
    schema_version: Mapped[int] = mapped_column(Integer, default=1)
    producer: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    consumer: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    population_stage: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )

    __table_args__ = (
        # One row per video per layer type
        UniqueConstraint(
            "video_id", "layer_name",
            name="uq_video_layer",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<GraphLayerRecord video_id={self.video_id[:12]}... "
            f"layer={self.layer_name} schema_v{self.schema_version}>"
        )


# ── Accounts ────────────────────────────────────────────────────────────

class User(Base):
    """A customer account.

    ``plan`` and ``is_admin`` are never set from request data: accounts are
    created as Free, non-admin users, and only operator tooling may change
    either column.
    """

    __tablename__ = "users"
    __table_args__ = (
        # Emails are stored normalised so the UNIQUE index is case-insensitive.
        CheckConstraint("email = lower(email)", name="ck_users_email_lowercase"),
        CheckConstraint("failed_login_count >= 0", name="ck_users_failed_login_nonneg"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_uuid)
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    display_name: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    plan: Mapped[str] = mapped_column(
        String(32), nullable=False, default="free", server_default="free"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=true()
    )
    is_admin: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    failed_login_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    locked_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    terms_accepted_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    password_changed_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow
    )
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=_utcnow, onupdate=_utcnow
    )

    def __repr__(self) -> str:
        return f"<User id={self.id[:8]}... plan={self.plan}>"


class UserSession(Base):
    """A login session. Only sha256(token) is stored."""

    __tablename__ = "user_sessions"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", name="fk_user_sessions_user_id_users", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, index=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)


class UsageEvent(Base):
    """Append-only usage ledger for future plan limits (not billing).

    ``idempotency_key`` (e.g. ``"<video_id>:source_seconds_processed"``) makes
    recording safe under retries. Deleting a project keeps its usage history
    (``video_id`` is set NULL) so quotas cannot be reset by deleting work.
    """

    __tablename__ = "usage_events"
    __table_args__ = (
        Index("ix_usage_events_user_period_kind", "user_id", "period", "kind"),
        CheckConstraint("quantity >= 0", name="ck_usage_events_quantity_nonneg"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", name="fk_usage_events_user_id_users", ondelete="CASCADE"),
        nullable=False,
    )
    video_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey(
            "media_jobs.video_id",
            name="fk_usage_events_video_id_media_jobs",
            ondelete="SET NULL",
        ),
        nullable=True,
        index=True,
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    quantity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    period: Mapped[str] = mapped_column(String(7), nullable=False)
    idempotency_key: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True, unique=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)


# ── Engine Factory ──────────────────────────────────────────────────────

# The only PostgreSQL driver we install (requirements.txt: psycopg2-binary).
POSTGRES_DRIVER = "postgresql+psycopg2"


def normalize_database_url(database_url: str) -> str:
    """Pin plain ``postgresql://`` / ``postgres://`` URLs to psycopg2.

    SQLAlchemy 2.1 changed the default driver for ``postgresql://`` to psycopg
    (v3), which is not installed, so a fresh image could not connect at all.
    An explicitly chosen driver (``postgresql+<driver>://``) is left alone.
    """
    from sqlalchemy.engine.url import make_url

    url = make_url(database_url)
    if url.drivername in ("postgresql", "postgres"):
        return url.set(drivername=POSTGRES_DRIVER).render_as_string(hide_password=False)
    return database_url


def _discard_pool_after_fork(engine) -> None:
    """A forked child (Celery prefork worker) must not reuse connections it
    inherited: two processes on one socket corrupt the protocol ("error with
    status PGRES_TUPLES_OK and no message from the libpq"). Repositories are
    built at import, before Celery forks, and ``init_db`` leaves a pooled
    connection behind. The child starts a fresh pool without closing the
    parent's connections (SQLAlchemy's documented ``dispose(close=False)``)."""
    if not hasattr(os, "register_at_fork"):        # Windows: no fork
        return
    ref = weakref.ref(engine)

    def _in_child() -> None:
        live = ref()
        if live is not None:
            live.dispose(close=False)

    os.register_at_fork(after_in_child=_in_child)


def create_db_engine(database_url: str, echo: bool = False):
    """
    Create a SQLAlchemy engine from a database URL.

    Supports both SQLite and PostgreSQL. SQLite gets cross-thread access and
    WAL mode because local ReelIQ runs execute pipeline jobs in worker
    threads that share the same database file.
    """
    is_sqlite = database_url.startswith("sqlite")
    kwargs: dict = {
        "echo": echo,
        "pool_pre_ping": True,
    }
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}

    engine = create_engine(normalize_database_url(database_url), **kwargs)
    _discard_pool_after_fork(engine)

    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, connection_record):  # noqa: ANN001
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                # SQLite ignores FOREIGN KEY clauses unless enabled per
                # connection. PostgreSQL always enforces them.
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

    return engine


# ── Additive migrations ─────────────────────────────────────────────────
# These only ADD missing tables, columns, indexes and constraints; they never
# drop, rename or rewrite anything, and every statement is idempotent.
# New tables come from ``create_all``. A versioned migration tool (Alembic,
# roadmap B7) is still planned for non-additive changes.
_SQLITE_ADDITIVE_COLUMNS: dict[str, dict[str, str]] = {
    "media_jobs": {
        "title": "VARCHAR(512)",
        "thumbnail_path": "TEXT",
        "config_json": "TEXT",
        "stages_json": "TEXT",
        "progress": "FLOAT DEFAULT 0",
        "current_stage": "VARCHAR(64)",
        "archived": "BOOLEAN DEFAULT 0",
        # SQLite allows ADD COLUMN ... REFERENCES only with a NULL default.
        "owner_id": "VARCHAR(36) REFERENCES users(id) ON DELETE RESTRICT",
    },
    "clip_candidate_records": {
        "caption_text": "TEXT",
        "caption_style": "VARCHAR(64)",
        "profile": "VARCHAR(64)",
        "edits_json": "TEXT",
        "output_path": "TEXT",
        "render_status": "VARCHAR(32) DEFAULT 'pending'",
        "render_error": "TEXT",
        "rendered_at": "DATETIME",
        "updated_at": "DATETIME",
    },
}

# PostgreSQL uses different type names from SQLite, so it has a separate map.
_POSTGRES_ADDITIVE_COLUMNS: dict[str, dict[str, str]] = {
    "media_jobs": {
        "title": "VARCHAR(512)",
        "thumbnail_path": "TEXT",
        "config_json": "TEXT",
        "stages_json": "TEXT",
        "progress": "DOUBLE PRECISION DEFAULT 0",
        "current_stage": "VARCHAR(64)",
        "archived": "BOOLEAN DEFAULT FALSE",
        # FK added separately below so it carries a stable, named constraint.
        "owner_id": "VARCHAR(36)",
    },
    "clip_candidate_records": {
        "caption_text": "TEXT",
        "caption_style": "VARCHAR(64)",
        "profile": "VARCHAR(64)",
        "edits_json": "TEXT",
        "output_path": "TEXT",
        "render_status": "VARCHAR(32) DEFAULT 'pending'",
        "render_error": "TEXT",
        "rendered_at": "TIMESTAMP",
        "updated_at": "TIMESTAMP",
    },
}

# Indexes an existing database may lack (fresh databases get them from the
# model definitions, under the same names).
_ADDITIVE_INDEXES: dict[str, tuple[str, tuple[str, ...]]] = {
    "ix_media_jobs_owner_created": ("media_jobs", ("owner_id", "created_at")),
}

# name -> (table, column, referenced table, referenced column, ON DELETE)
_POSTGRES_ADDITIVE_FOREIGN_KEYS: dict[str, tuple[str, str, str, str, str]] = {
    "fk_media_jobs_owner_id_users": ("media_jobs", "owner_id", "users", "id", "RESTRICT"),
}

# Serialises schema work when API and worker processes start together.
_PG_MIGRATION_LOCK_KEY = 0x5245454C  # "REEL"


def pending_migrations(engine) -> list[str]:
    """Describe schema changes ``init_db`` would apply (empty = up to date)."""
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    pending = [
        f"table {name}"
        for name in Base.metadata.tables
        if name not in existing_tables
    ]
    dialect = getattr(engine.dialect, "name", "")
    column_map = (
        _POSTGRES_ADDITIVE_COLUMNS if dialect == "postgresql" else _SQLITE_ADDITIVE_COLUMNS
    )
    for table, columns in column_map.items():
        if table not in existing_tables:
            continue
        present = {col["name"] for col in inspector.get_columns(table)}
        pending += [f"column {table}.{name}" for name in columns if name not in present]
    for index, (table, _cols) in _ADDITIVE_INDEXES.items():
        if table in existing_tables:
            names = {ix["name"] for ix in inspector.get_indexes(table)}
            if index not in names:
                pending.append(f"index {index}")
    if dialect == "postgresql":
        for fk, (table, *_rest) in _POSTGRES_ADDITIVE_FOREIGN_KEYS.items():
            if table in existing_tables:
                names = {f.get("name") for f in inspector.get_foreign_keys(table)}
                if fk not in names:
                    pending.append(f"foreign key {fk}")
    return pending


def _create_index_sql(index: str, table: str, columns: tuple[str, ...]) -> str:
    cols = ", ".join(f'"{c}"' for c in columns)
    return f'CREATE INDEX IF NOT EXISTS "{index}" ON "{table}" ({cols})'


def _migrate_sqlite(engine) -> None:
    if not str(engine.url).startswith("sqlite"):
        return
    from sqlalchemy.exc import OperationalError

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table, columns in _SQLITE_ADDITIVE_COLUMNS.items():
            if table not in existing_tables:
                continue
            existing_columns = {
                col["name"] for col in inspector.get_columns(table)
            }
            for name, ddl_type in columns.items():
                if name in existing_columns:
                    continue
                try:
                    conn.execute(
                        text(f'ALTER TABLE "{table}" ADD COLUMN "{name}" {ddl_type}')
                    )
                except OperationalError as exc:
                    # Another process added it between inspection and ALTER.
                    if "duplicate column" not in str(exc).lower():
                        raise
        for index, (table, cols) in _ADDITIVE_INDEXES.items():
            if table in existing_tables:
                conn.execute(text(_create_index_sql(index, table, cols)))


def _migrate_postgres(engine, conn=None) -> None:
    if getattr(engine.dialect, "name", "") != "postgresql":
        return
    if conn is None:
        with engine.begin() as own:
            _migrate_postgres(engine, own)
        return
    inspector = inspect(conn)
    existing_tables = set(inspector.get_table_names())
    for table, columns in _POSTGRES_ADDITIVE_COLUMNS.items():
        if table not in existing_tables:
            continue
        existing_columns = {col["name"] for col in inspector.get_columns(table)}
        for name, ddl_type in columns.items():
            if name not in existing_columns:
                conn.execute(
                    text(
                        f'ALTER TABLE "{table}" '
                        f'ADD COLUMN IF NOT EXISTS "{name}" {ddl_type}'
                    )
                )
    for index, (table, cols) in _ADDITIVE_INDEXES.items():
        if table in existing_tables:
            conn.execute(text(_create_index_sql(index, table, cols)))
    for fk, (table, column, ref_table, ref_column, on_delete) in (
        _POSTGRES_ADDITIVE_FOREIGN_KEYS.items()
    ):
        if table not in existing_tables:
            continue
        conn.execute(
            text(
                "DO $$ BEGIN "
                f"IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = '{fk}') THEN "
                f'ALTER TABLE "{table}" ADD CONSTRAINT "{fk}" '
                f'FOREIGN KEY ("{column}") REFERENCES "{ref_table}" ("{ref_column}") '
                f"ON DELETE {on_delete}; "
                "END IF; END $$"
            )
        )


class MigrationBackupError(RuntimeError):
    """A pre-migration backup failed, so the migration was not applied."""


def _sqlite_file(engine):
    from pathlib import Path

    database = getattr(engine.url, "database", None)
    if not database or database == ":memory:" or database.startswith("file:"):
        return None
    path = Path(database)
    return path if path.is_file() else None


def _backup_before_sqlite_migration(engine, backup_dir) -> None:
    """Snapshot an existing SQLite database before changing its schema."""
    import logging
    from pathlib import Path

    from infrastructure.config import default_infra_config as cfg

    if not cfg.DB_AUTO_BACKUP:
        return
    path = _sqlite_file(engine)
    if path is None:
        return
    existing = set(inspect(engine).get_table_names())
    if not existing & set(Base.metadata.tables):
        return  # brand-new database: nothing to protect
    pending = pending_migrations(engine)
    if not pending:
        return

    from .backup import BackupError, snapshot

    root = Path(backup_dir) if backup_dir else Path(cfg.STORAGE_BASE) / "backups"
    log = logging.getLogger("horizon.database.migrations")
    try:
        result = snapshot(path, root, label="auto-pre-migration")
    except BackupError as exc:
        if not pending_migrations(engine):
            return  # another process migrated while we were copying
        raise MigrationBackupError(
            f"Schema migration skipped: pre-migration backup failed ({exc}). "
            "Stop other processes using the database and restart, or take a "
            "manual backup and set HORIZON_DB_AUTO_BACKUP=false."
        ) from exc
    log.warning(
        "Database backed up before schema migration: %s (pending: %s)",
        result.backup_dir,
        ", ".join(pending),
    )


def init_db(engine, *, backup_dir=None) -> None:
    """Create missing tables and apply safe additive migrations."""
    dialect = getattr(engine.dialect, "name", "")
    if dialect == "postgresql":
        with engine.begin() as conn:
            conn.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _PG_MIGRATION_LOCK_KEY},
            )
            Base.metadata.create_all(conn)
            _migrate_postgres(engine, conn)
        return
    if dialect == "sqlite":
        _backup_before_sqlite_migration(engine, backup_dir)
    Base.metadata.create_all(engine)
    _migrate_sqlite(engine)
