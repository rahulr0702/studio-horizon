"""B2 stage 2: schema migration, foreign keys and recovery.

Each test runs on SQLite and PostgreSQL (see conftest.py). Legacy databases
are built from the exact schemas of the real pre-B2 databases.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from infrastructure.auth import passwords
from infrastructure.database import models
from infrastructure.database.models import init_db, pending_migrations
from infrastructure.database.repository import Repository
from infrastructure.database.users import (
    DuplicateEmailError,
    InvalidEmailError,
    UserRepository,
    normalize_email,
)

from _b2_db import create_legacy_schema

NOW = datetime(2026, 11, 12, 12, 0, 0)
NEW_TABLES = {"users", "user_sessions", "usage_events"}

# Legacy jobs in every lifecycle position, including queued / in-flight work.
LEGACY_JOBS = [
    ("job_queued", "queued", 0.0, "queued"),
    ("job_transcribing", "transcribing", 0.31, "transcription"),
    ("job_rendering", "rendering", 0.8, "rendering"),
    ("job_done", "completed", 1.0, "export"),
    ("job_failed", "failed", 0.2, "acquisition"),
    ("job_cancelled", "cancelled", 0.1, "cancelled"),
]


def _rich_legacy(engine) -> bool:
    """The SQLite legacy DB is newer than the PostgreSQL one (which predates
    title/config/progress columns). Seed only what each schema really has."""
    return engine.dialect.name == "sqlite"


def _insert_legacy_rows(engine) -> None:
    rich = _rich_legacy(engine)
    with engine.begin() as conn:
        for vid, status, progress, stage in LEGACY_JOBS:
            extra_cols = ", progress" if rich else ""
            extra_vals = ", :p" if rich else ""
            conn.execute(
                text(
                    "INSERT INTO media_jobs (video_id, source_type, source_url, "
                    f"content_hash, status, was_normalized, created_at, updated_at{extra_cols}) "
                    f"VALUES (:v, 'youtube', :u, :h, :st, :wn, :ca, :ua{extra_vals})"
                ),
                {"v": vid, "u": f"https://www.youtube.com/watch?v={vid}", "h": vid[:8],
                 "st": status, "wn": False, "ca": NOW, "ua": NOW, "p": progress},
            )
            if rich:
                conn.execute(
                    text("UPDATE media_jobs SET title=:t, config_json=:c, stages_json='[]', "
                         "progress=:p, current_stage=:s, archived=:ar WHERE video_id=:v"),
                    {"t": f"Title {vid}", "c": json.dumps({"clip_count": 3}), "p": progress,
                     "s": stage, "ar": False, "v": vid},
                )
        conn.execute(text(
            "INSERT INTO artifact_records (artifact_id, video_id, artifact_type, file_path, "
            "storage_class, created_at) VALUES ('a1', 'job_done', 'rendered_clip', "
            "'/data/x.mp4', 'hot', :ca)"), {"ca": NOW})
        if rich:
            conn.execute(text(
                "INSERT INTO clip_candidate_records (clip_id, video_id, rank, start_time, "
                "end_time, engagement_score, duration_seconds, render_status, created_at, "
                "updated_at) VALUES ('c1', 'job_done', 1, 1.0, 21.0, 0.8, 20.0, 'ready', :ca, :ca)"),
                {"ca": NOW})
        else:
            conn.execute(text(
                "INSERT INTO clip_candidate_records (clip_id, video_id, rank, start_time, "
                "end_time, engagement_score, duration_seconds, created_at) VALUES "
                "('c1', 'job_done', 1, 1.0, 21.0, 0.8, 20.0, :ca)"), {"ca": NOW})
        conn.execute(text(
            "INSERT INTO graph_layer_records (id, video_id, layer_name, data, schema_version, "
            "created_at, updated_at) VALUES ('g1', 'job_done', 'speech', '{}', 1, :ca, :ca)"),
            {"ca": NOW})


def _snapshot_rows(engine) -> dict[str, list[tuple]]:
    """Contents of the pre-existing columns, for before/after equality."""
    job_cols = "video_id, source_type, source_url, content_hash, status, created_at"
    if _rich_legacy(engine):
        job_cols += ", title, config_json, progress, current_stage"
    queries = {
        "media_jobs": f"SELECT {job_cols} FROM media_jobs ORDER BY video_id",
        "artifact_records": "SELECT artifact_id, video_id, file_path FROM artifact_records",
        "clip_candidate_records": "SELECT clip_id, video_id, start_time, end_time FROM clip_candidate_records",
        "graph_layer_records": "SELECT id, video_id, layer_name FROM graph_layer_records",
    }
    with engine.connect() as conn:
        return {k: [tuple(r) for r in conn.execute(text(q))] for k, q in queries.items()}


def _schema_signature(engine) -> dict:
    insp = inspect(engine)
    signature = {}
    for table in sorted(insp.get_table_names()):
        signature[table] = {
            "columns": sorted(c["name"] for c in insp.get_columns(table)),
            "fks": sorted(
                (tuple(f["constrained_columns"]), f["referred_table"])
                for f in insp.get_foreign_keys(table)
            ),
            "b2_indexes": sorted(
                ix["name"] for ix in insp.get_indexes(table)
                if ix["name"] == "ix_media_jobs_owner_created"
            ),
        }
    return signature


def _legacy_engine(make_engine):
    engine = make_engine()
    create_legacy_schema(engine)
    _insert_legacy_rows(engine)
    return engine


def _make_user(engine, email="owner@example.com"):
    return UserRepository(engine).create_user(
        email=email,
        password_hash=passwords.hash_password("correct horse battery"),
        terms_accepted_at=NOW,
    )


# ── Fresh database ───────────────────────────────────────────────────────────
def test_fresh_database_has_full_schema(make_engine):
    engine = make_engine()
    init_db(engine)
    insp = inspect(engine)
    assert NEW_TABLES <= set(insp.get_table_names())
    assert "owner_id" in {c["name"] for c in insp.get_columns("media_jobs")}
    owner_fk = [f for f in insp.get_foreign_keys("media_jobs") if f["referred_table"] == "users"]
    assert owner_fk and owner_fk[0]["constrained_columns"] == ["owner_id"]
    session_fks = insp.get_foreign_keys("user_sessions")
    assert session_fks[0]["referred_table"] == "users"
    assert {ix["name"] for ix in insp.get_indexes("media_jobs")} >= {"ix_media_jobs_owner_created"}
    assert {ix["name"] for ix in insp.get_indexes("user_sessions")} >= {
        "ix_user_sessions_user_id", "ix_user_sessions_expires_at"}
    assert pending_migrations(engine) == []


def test_init_db_is_idempotent(make_engine):
    engine = make_engine()
    for _ in range(3):
        init_db(engine)
    first = _schema_signature(engine)
    init_db(engine)
    assert _schema_signature(engine) == first
    assert pending_migrations(engine) == []


# ── Legacy migration ─────────────────────────────────────────────────────────
def test_legacy_database_is_detected_as_pending(make_engine):
    engine = _legacy_engine(make_engine)
    pending = pending_migrations(engine)
    assert "column media_jobs.owner_id" in pending
    assert "index ix_media_jobs_owner_created" in pending
    assert {"table users", "table user_sessions", "table usage_events"} <= set(pending)


def test_legacy_migration_preserves_every_row_and_leaves_projects_unowned(make_engine, tmp_path):
    engine = _legacy_engine(make_engine)
    before = _snapshot_rows(engine)
    init_db(engine, backup_dir=tmp_path / "backups")
    assert _snapshot_rows(engine) == before
    with engine.connect() as conn:
        owners = conn.execute(text("SELECT owner_id FROM media_jobs")).fetchall()
        assert len(owners) == len(LEGACY_JOBS)
        assert all(row[0] is None for row in owners)
        assert conn.execute(text("SELECT COUNT(*) FROM users")).scalar() == 0
    assert pending_migrations(engine) == []


def test_registering_a_user_never_claims_legacy_projects(make_engine, tmp_path):
    engine = _legacy_engine(make_engine)
    init_db(engine, backup_dir=tmp_path / "b")
    _make_user(engine, "first@example.com")
    _make_user(engine, "second@example.com")
    init_db(engine, backup_dir=tmp_path / "b")  # e.g. an app restart
    with engine.connect() as conn:
        assert conn.execute(
            text("SELECT COUNT(*) FROM media_jobs WHERE owner_id IS NOT NULL")
        ).scalar() == 0


def test_migrated_schema_matches_model_definitions(make_engine, tmp_path):
    """A migrated legacy DB has every column, FK and B2 index a fresh DB has."""
    engine = _legacy_engine(make_engine)
    init_db(engine, backup_dir=tmp_path / "b")
    insp = inspect(engine)
    for table in models.Base.metadata.sorted_tables:
        db_cols = {c["name"] for c in insp.get_columns(table.name)}
        assert {c.name for c in table.columns} <= db_cols, table.name
        db_fks = {
            (tuple(f["constrained_columns"]), f["referred_table"])
            for f in insp.get_foreign_keys(table.name)
        }
        for fk in table.foreign_key_constraints:
            key = (tuple(c.name for c in fk.columns), fk.referred_table.name)
            assert key in db_fks, (table.name, key)
    owner_index = [ix for ix in insp.get_indexes("media_jobs")
                   if ix["name"] == "ix_media_jobs_owner_created"]
    assert owner_index and owner_index[0]["column_names"] == ["owner_id", "created_at"]
    if engine.dialect.name == "postgresql":
        names = {f["name"] for f in insp.get_foreign_keys("media_jobs")}
        assert "fk_media_jobs_owner_id_users" in names


def test_queued_and_in_flight_jobs_keep_working_after_migration(make_engine, tmp_path):
    """Workers resume legacy jobs through the normal repository API."""
    engine = _legacy_engine(make_engine)
    init_db(engine, backup_dir=tmp_path / "b")
    repo = Repository(engine=engine)

    queued = repo.get_job("job_queued")
    assert queued.status == "queued" and queued.owner_id is None
    if engine.dialect.name == "sqlite":
        assert json.loads(queued.config_json) == {"clip_count": 3}
    else:  # older legacy schema: columns were added with safe defaults
        assert queued.progress == 0.0 and queued.archived is False

    repo.update_job("job_queued", status="transcribing", progress=0.25,
                    current_stage="transcription")
    repo.update_job_status("job_transcribing", "completed")
    assert repo.get_job("job_queued").status == "transcribing"
    assert repo.get_job("job_transcribing").status == "completed"
    assert [c.clip_id for c in repo.get_clip_candidates("job_done")] == ["c1"]
    assert len(repo.get_artifacts("job_done")) == 1
    statuses = {j.video_id: j.status for j in repo.list_jobs(limit=50)}
    assert statuses["job_rendering"] == "rendering"


def test_pre_b2_style_inserts_still_work_after_migration(make_engine, tmp_path):
    """Old code that knows nothing about owner_id can still write jobs."""
    engine = _legacy_engine(make_engine)
    init_db(engine, backup_dir=tmp_path / "b")
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO media_jobs (video_id, source_type, progress, status, "
            "was_normalized, created_at, updated_at) VALUES "
            "('old_code_job', 'local', 0, 'queued', :f, :n, :n)"), {"f": False, "n": NOW})
    assert Repository(engine=engine).get_job("old_code_job").owner_id is None


# ── Foreign keys ─────────────────────────────────────────────────────────────
@pytest.fixture
def migrated(make_engine):
    engine = make_engine()
    init_db(engine)
    return engine


def _job(engine, video_id, owner_id=None):
    Repository(engine=engine).create_job(video_id, "local")
    if owner_id is not None:
        with engine.begin() as conn:
            conn.execute(text("UPDATE media_jobs SET owner_id = :o WHERE video_id = :v"),
                         {"o": owner_id, "v": video_id})


def test_owner_must_reference_an_existing_user(migrated):
    _job(migrated, "v1")
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(text("UPDATE media_jobs SET owner_id = 'no-such-user' WHERE video_id = 'v1'"))


def test_user_owning_projects_cannot_be_deleted(migrated):
    user = _make_user(migrated)
    _job(migrated, "v1", owner_id=user.id)
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": user.id})
    assert Repository(engine=migrated).get_job("v1").owner_id == user.id


def test_deleting_a_user_cascades_sessions_and_usage(migrated):
    user = _make_user(migrated)
    with migrated.begin() as conn:
        conn.execute(text(
            "INSERT INTO user_sessions (token_hash, user_id, created_at, last_seen_at, expires_at) "
            "VALUES (:h, :u, :n, :n, :n)"), {"h": "a" * 64, "u": user.id, "n": NOW})
        conn.execute(text(
            "INSERT INTO usage_events (user_id, kind, quantity, period, created_at) "
            "VALUES (:u, 'job_submitted', 1, '2026-11', :n)"), {"u": user.id, "n": NOW})
        conn.execute(text("DELETE FROM users WHERE id = :u"), {"u": user.id})
    with migrated.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM user_sessions")).scalar() == 0
        assert conn.execute(text("SELECT COUNT(*) FROM usage_events")).scalar() == 0


def test_session_requires_existing_user(migrated):
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(text(
                "INSERT INTO user_sessions (token_hash, user_id, created_at, last_seen_at, "
                "expires_at) VALUES (:h, 'ghost', :n, :n, :n)"), {"h": "b" * 64, "n": NOW})


def test_deleting_a_project_keeps_usage_history(migrated):
    user = _make_user(migrated)
    _job(migrated, "v1", owner_id=user.id)
    with migrated.begin() as conn:
        conn.execute(text(
            "INSERT INTO usage_events (user_id, video_id, kind, quantity, period, "
            "idempotency_key, created_at) VALUES (:u, 'v1', 'source_seconds_processed', "
            "600, '2026-11', 'v1:source_seconds_processed', :n)"), {"u": user.id, "n": NOW})
    assert Repository(engine=migrated).delete_job("v1") is True
    with migrated.connect() as conn:
        row = conn.execute(text("SELECT video_id, quantity FROM usage_events")).one()
    assert row[0] is None and row[1] == 600


def test_delete_job_with_graph_layers_and_exports(migrated):
    """Regression: enforced FKs used to make this fail (always, on PostgreSQL)."""
    repo = Repository(engine=migrated)
    _job(migrated, "v1")
    repo.save_graph_layer("v1", "speech", json.dumps({"segments": []}))
    with migrated.begin() as conn:
        conn.execute(text(
            "INSERT INTO export_records (export_id, video_id, export_type, file_path, created_at) "
            "VALUES ('e1', 'v1', 'zip', '/x.zip', :n)"), {"n": NOW})
    assert repo.delete_job("v1") is True
    with migrated.connect() as conn:
        for table in ("graph_layer_records", "export_records", "media_jobs"):
            assert conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar() == 0


def test_usage_idempotency_key_is_unique(migrated):
    user = _make_user(migrated)
    stmt = text(
        "INSERT INTO usage_events (user_id, kind, quantity, period, idempotency_key, created_at) "
        "VALUES (:u, 'job_submitted', 1, '2026-11', 'k1', :n)")
    with migrated.begin() as conn:
        conn.execute(stmt, {"u": user.id, "n": NOW})
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(stmt, {"u": user.id, "n": NOW})


def test_negative_usage_rejected(migrated):
    user = _make_user(migrated)
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(text(
                "INSERT INTO usage_events (user_id, kind, quantity, period, created_at) "
                "VALUES (:u, 'job_submitted', -1, '2026-11', :n)"), {"u": user.id, "n": NOW})


# ── Users ────────────────────────────────────────────────────────────────────
def test_new_users_are_free_and_never_admin(migrated):
    user = _make_user(migrated, "  Someone@Example.COM ")
    stored = UserRepository(migrated).get_by_id(user.id)
    assert stored.email == "someone@example.com"
    assert stored.plan == "free" and stored.is_admin is False and stored.is_active is True
    assert stored.failed_login_count == 0
    assert stored.password_hash.startswith("scrypt$")


def test_create_user_has_no_privilege_parameters():
    import inspect as pyinspect

    params = set(pyinspect.signature(UserRepository.create_user).parameters)
    assert not params & {"is_admin", "plan", "is_active", "role"}
    with pytest.raises(TypeError):
        UserRepository.create_user(None, email="x@example.com", password_hash="scrypt$x",
                                   terms_accepted_at=NOW, is_admin=True)


def test_server_defaults_deny_admin_for_raw_inserts(migrated):
    """Even an INSERT that omits the columns gets plan=free, is_admin=false."""
    with migrated.begin() as conn:
        conn.execute(text(
            "INSERT INTO users (id, email, password_hash, terms_accepted_at, "
            "password_changed_at, created_at, updated_at) VALUES "
            "('u-raw', 'raw@example.com', 'scrypt$x', :n, :n, :n, :n)"), {"n": NOW})
        row = conn.execute(text(
            "SELECT plan, is_admin, is_active, failed_login_count FROM users WHERE id='u-raw'"
        )).one()
    assert row[0] == "free" and not row[1] and row[2] and row[3] == 0


def test_duplicate_email_is_case_insensitive(migrated):
    _make_user(migrated, "dup@example.com")
    with pytest.raises(DuplicateEmailError):
        _make_user(migrated, "DUP@Example.com")


def test_mixed_case_email_rejected_at_database_level(migrated):
    with pytest.raises(IntegrityError):
        with migrated.begin() as conn:
            conn.execute(text(
                "INSERT INTO users (id, email, password_hash, terms_accepted_at, "
                "password_changed_at, created_at, updated_at) VALUES "
                "('u2', 'Mixed@Example.com', 'scrypt$x', :n, :n, :n, :n)"), {"n": NOW})


def test_raw_password_cannot_be_stored(migrated):
    with pytest.raises(ValueError):
        UserRepository(migrated).create_user(
            email="a@example.com", password_hash="hunter2-plaintext", terms_accepted_at=NOW)


@pytest.mark.parametrize("bad", ["", "no-at-sign", "a@b", "a@@b.com", "a b@c.com",
                                 "a@b..com", "x" * 330 + "@e.com", None, "a@b.c\x00m"])
def test_invalid_emails_rejected(bad):
    with pytest.raises(InvalidEmailError):
        normalize_email(bad)


def test_lookup_by_email(migrated):
    user = _make_user(migrated, "find@example.com")
    repo = UserRepository(migrated)
    assert repo.get_by_email(" FIND@example.com").id == user.id
    assert repo.get_by_email("missing@example.com") is None
    assert repo.get_by_email("not an email") is None
    assert repo.get_by_id("") is None


# ── Backup, failure and recovery ─────────────────────────────────────────────
def test_sqlite_legacy_migration_takes_verified_backup_first(make_engine, tmp_path):
    engine = _legacy_engine(make_engine)
    if engine.dialect.name != "sqlite":
        pytest.skip("automatic file backup is SQLite-only; PostgreSQL uses pg_dump")
    root = tmp_path / "auto-backups"
    init_db(engine, backup_dir=root)
    backups = list(root.iterdir())
    assert len(backups) == 1
    manifest = json.loads((backups[0] / "manifest.json").read_text())
    assert manifest["integrity"] == "ok" and manifest["restore_verified"] is True
    assert manifest["table_counts"]["media_jobs"] == len(LEGACY_JOBS)
    assert "users" not in manifest["table_counts"]  # taken before any change
    init_db(engine, backup_dir=root)  # nothing pending -> no second backup
    assert len(list(root.iterdir())) == 1


def test_fresh_sqlite_database_takes_no_backup(make_engine, tmp_path):
    engine = make_engine()
    root = tmp_path / "auto-backups"
    init_db(engine, backup_dir=root)
    assert not root.exists()


def test_failed_backup_blocks_migration(make_engine, tmp_path, monkeypatch):
    engine = _legacy_engine(make_engine)
    if engine.dialect.name != "sqlite":
        pytest.skip("SQLite-only behaviour")
    from infrastructure.database import backup

    def boom(*_a, **_k):
        raise backup.BackupError("disk full")

    monkeypatch.setattr(backup, "snapshot", boom)
    with pytest.raises(models.MigrationBackupError):
        init_db(engine, backup_dir=tmp_path / "b")
    assert "column media_jobs.owner_id" in pending_migrations(engine)
    assert {"table users"} <= set(pending_migrations(engine))


def test_interrupted_migration_leaves_usable_db_and_rerun_completes(make_engine, tmp_path, monkeypatch):
    """Inject a failure after the column is added; data and old code stay intact."""
    engine = _legacy_engine(make_engine)
    before = _snapshot_rows(engine)
    # Fail on the index step, i.e. after columns were added. (Invalid SQL is
    # used because SQLite silently accepts an unknown quoted column name.)
    monkeypatch.setattr(models, "_create_index_sql", lambda *a: "CREATE INDEX broken syntax (")
    with pytest.raises(Exception):
        init_db(engine, backup_dir=tmp_path / "b")
    assert _snapshot_rows(engine) == before
    with engine.begin() as conn:  # pre-B2 code still works mid-way
        conn.execute(text("UPDATE media_jobs SET status = 'transcribing' WHERE video_id = 'job_queued'"))

    if engine.dialect.name == "postgresql":
        # Transactional DDL: nothing from the failed run is left behind.
        cols = {c["name"] for c in inspect(engine).get_columns("media_jobs")}
        assert "owner_id" not in cols
        assert "users" not in inspect(engine).get_table_names()

    monkeypatch.undo()
    init_db(engine, backup_dir=tmp_path / "b2")
    assert pending_migrations(engine) == []
    with engine.connect() as conn:
        assert conn.execute(text(
            "SELECT status FROM media_jobs WHERE video_id='job_queued'")).scalar() == "transcribing"
        assert conn.execute(text(
            "SELECT COUNT(*) FROM media_jobs WHERE owner_id IS NOT NULL")).scalar() == 0


def test_restore_from_backup_recovers_pre_migration_state(make_engine, tmp_path):
    engine = _legacy_engine(make_engine)
    if engine.dialect.name != "sqlite":
        pytest.skip("SQLite file restore; PostgreSQL restore uses pg_restore")
    before = _snapshot_rows(engine)
    root = tmp_path / "bk"
    init_db(engine, backup_dir=root)
    from infrastructure.database.backup import restore

    consolidated = next(root.iterdir()) / "b2.consolidated.db"
    target = tmp_path / "restored" / "b2.db"
    counts = restore(consolidated, target)
    assert counts["media_jobs"] == len(LEGACY_JOBS) and "users" not in counts
    restored = models.create_db_engine(f"sqlite:///{target.as_posix()}")
    try:
        assert _snapshot_rows(restored) == before
        assert "owner_id" not in {c["name"] for c in inspect(restored).get_columns("media_jobs")}
    finally:
        restored.dispose()
