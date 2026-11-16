"""B2 stage 5: usage recording (runs on SQLite and PostgreSQL, see conftest)."""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from infrastructure import usage
from infrastructure.auth import passwords
from infrastructure.database.models import init_db
from infrastructure.database.repository import Repository
from infrastructure.database.users import UserRepository

NOW = datetime(2026, 11, 12, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def engine(make_engine):
    e = make_engine()
    init_db(e)
    return e


@pytest.fixture
def repo(engine):
    return Repository(engine=engine)


@pytest.fixture
def users(engine):
    r = UserRepository(engine)
    h = passwords.hash_password("correct horse battery")
    return [r.create_user(email=f"usage{i}@example.com", password_hash=h,
                          terms_accepted_at=NOW).id for i in range(2)]


def _job(repo, video_id, owner, *, duration=90.0, status="transcribing"):
    repo.create_job(video_id, "youtube", source_url=f"https://youtu.be/{video_id}",
                    title=f"Private title {video_id}", owner_id=owner)
    repo.update_job(video_id, status=status, duration_seconds=duration)


def _clip(repo, video_id, clip_id="clip000000000001", profile="tiktok"):
    repo.save_clip_candidates(video_id, [{
        "clip_id": clip_id, "rank": 1, "start_time": 1.0, "end_time": 9.0,
        "engagement_score": 0.5, "reasons": [], "caption_style": "default",
        "profile": profile}])
    return clip_id


def _rows(engine, **where):
    clause = " AND ".join(f"{k} = :{k}" for k in where) or "1=1"
    with engine.connect() as conn:
        return conn.execute(text(
            f"SELECT user_id, video_id, kind, quantity, period, idempotency_key "
            f"FROM usage_events WHERE {clause} ORDER BY kind"), where).fetchall()


# ── Job completion ───────────────────────────────────────────────────────────
def test_completed_job_records_job_and_measured_seconds(engine, repo, users):
    _job(repo, "v1", users[0], duration=125.5)
    repo.update_job_status("v1", "completed", guard_cancelled=True)
    rows = _rows(engine)
    assert [(r.kind, r.quantity, r.user_id, r.video_id) for r in rows] == [
        ("job_completed", 1.0, users[0], "v1"),
        ("source_seconds_processed", 125.5, users[0], "v1"),
    ]
    assert {r.idempotency_key for r in rows} == {
        "job_completed:v1", "source_seconds_processed:v1"}


def test_update_job_completion_path_also_records(engine, repo, users):
    _job(repo, "v2", users[0])
    repo.update_job("v2", status="completed", progress=100.0)
    assert {r.kind for r in _rows(engine)} == {"job_completed", "source_seconds_processed"}


@pytest.mark.parametrize("status", ["failed", "cancelled", "rendering", "exporting", "queued"])
def test_non_completed_outcomes_record_nothing(engine, repo, users, status):
    _job(repo, "v3", users[0])
    repo.update_job_status("v3", status)
    repo.update_job("v3", status=status, error_message="boom")
    assert _rows(engine) == []


def test_worker_cannot_complete_a_cancelled_job_into_usage(engine, repo, users):
    _job(repo, "v4", users[0])
    repo.update_job_status("v4", "cancelled")
    assert repo.update_job_status("v4", "completed", guard_cancelled=True) is None
    assert _rows(engine) == []


def test_failed_then_retried_job_counts_once_on_success(engine, repo, users):
    _job(repo, "v5", users[0])
    repo.update_job_status("v5", "failed", error_message="x")
    repo.update_job("v5", status="queued", clear_error=True)
    repo.update_job_status("v5", "completed", guard_cancelled=True)
    assert [r.kind for r in _rows(engine, kind="job_completed")] == ["job_completed"]


def test_duplicate_completion_callbacks_do_not_double_count(engine, repo, users):
    _job(repo, "v6", users[0])
    for _ in range(4):
        repo.update_job_status("v6", "completed", guard_cancelled=True)
        repo.update_job("v6", status="completed", progress=100.0)
    assert len(_rows(engine)) == 2


@pytest.mark.parametrize("duration", [None, 0, -5.0, math.nan, math.inf, 86401.0])
def test_unreliable_duration_is_never_recorded(engine, repo, users, duration):
    repo.create_job("v7", "youtube", owner_id=users[0])
    if duration is not None:
        with engine.begin() as conn:
            if isinstance(duration, float) and not math.isfinite(duration):
                pytest.skip("non-finite floats are not storable in every database")
            conn.execute(text("UPDATE media_jobs SET duration_seconds = :d WHERE video_id='v7'"),
                         {"d": duration})
    repo.update_job_status("v7", "completed")
    assert [r.kind for r in _rows(engine)] == ["job_completed"]


def test_unreliable_duration_rejected_at_function_level():
    class FakeJob:
        status, owner_id, video_id = "completed", "u", "vx"

    recorded = []

    class FakeSession:
        pass

    original = usage._insert_ignore
    usage._insert_ignore = lambda s, values: recorded.append(values["kind"]) or True
    try:
        for bad in (math.nan, math.inf, -1.0, 0.0):
            FakeJob.duration_seconds = bad
            recorded.clear()
            usage.record_job_completed(FakeSession(), FakeJob())
            assert recorded == ["job_completed"]
    finally:
        usage._insert_ignore = original


def test_legacy_unowned_job_records_nothing(engine, repo):
    _job(repo, "legacy1", None)
    repo.update_job_status("legacy1", "completed")
    cid = _clip(repo, "legacy1")
    repo.update_clip(cid, render_status="ready", output_path="/r/x.mp4")
    assert _rows(engine) == []
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM usage_events")).scalar() == 0


# ── Clip rendering ───────────────────────────────────────────────────────────
def test_rendered_clip_counts_once_per_version(engine, repo, users):
    _job(repo, "v8", users[0])
    cid = _clip(repo, "v8")
    repo.update_clip(cid, render_status="rendering")
    repo.update_clip(cid, render_status="ready", output_path="/r/a.mp4")
    repo.update_clip(cid, render_status="ready", output_path="/r/a.mp4")  # worker retry
    assert len(_rows(engine, kind="clip_rendered")) == 1

    # The user edits the clip, then it is rendered again: a new version.
    repo.update_clip(cid, edits={"edit_count": 1}, render_status="stale", clear_output=True)
    repo.update_clip(cid, render_status="ready", output_path="/r/a.mp4")
    keys = [r.idempotency_key for r in _rows(engine, kind="clip_rendered")]
    assert sorted(keys) == [f"clip_rendered:{cid}:v0:tiktok", f"clip_rendered:{cid}:v1:tiktok"]


def test_failed_or_fileless_render_records_nothing(engine, repo, users):
    _job(repo, "v9", users[0])
    cid = _clip(repo, "v9")
    repo.update_clip(cid, render_status="failed", render_error="ffmpeg exploded")
    repo.update_clip(cid, render_status="ready")  # no output file
    assert _rows(engine, kind="clip_rendered") == []


def test_clip_usage_goes_to_job_owner(engine, repo, users):
    _job(repo, "v10", users[1])
    cid = _clip(repo, "v10")
    repo.update_clip(cid, render_status="ready", output_path="/r/b.mp4")
    assert [r.user_id for r in _rows(engine, kind="clip_rendered")] == [users[1]]


# ── Uploads ──────────────────────────────────────────────────────────────────
def test_upload_bytes_recorded_for_job_owner_once(engine, repo, users):
    _job(repo, "v11", users[0])
    store = usage.UsageRepository(engine)
    assert store.record_upload("v11", 4096) is True
    assert store.record_upload("v11", 4096) is False
    assert [(r.kind, r.quantity, r.user_id) for r in _rows(engine)] == [
        ("upload_bytes", 4096.0, users[0])]


def test_upload_for_unowned_or_missing_job_or_zero_bytes_is_ignored(engine, repo):
    _job(repo, "legacy2", None)
    store = usage.UsageRepository(engine)
    assert store.record_upload("legacy2", 100) is False
    assert store.record_upload("does-not-exist", 100) is False
    assert store.record_upload("legacy2", 0) is False
    assert _rows(engine) == []


# ── Concurrency ──────────────────────────────────────────────────────────────
def test_concurrent_workers_record_exactly_once(make_engine, engine, repo, users):
    _job(repo, "v12", users[0])
    cid = _clip(repo, "v12")
    workers = [Repository(engine=make_engine()) for _ in range(6)]
    barrier = threading.Barrier(len(workers))
    errors = []

    def run(worker):
        try:
            barrier.wait()
            for _ in range(3):
                worker.update_job_status("v12", "completed", guard_cancelled=True)
                worker.update_clip(cid, render_status="ready", output_path="/r/c.mp4")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(w,)) for w in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    counts = {}
    for r in _rows(engine):
        counts[r.kind] = counts.get(r.kind, 0) + 1
    assert counts == {"job_completed": 1, "source_seconds_processed": 1, "clip_rendered": 1}


# ── Reporting ────────────────────────────────────────────────────────────────
def _record(engine, user, video, kind, qty, at):
    with Session(engine) as session:
        usage._insert_ignore(session, usage._event(user, kind, qty, None,
                                                   f"{kind}:{video}", at))
        session.commit()


def test_utc_calendar_month_boundaries(engine, users):
    u = users[0]
    _record(engine, u, "a", "upload_bytes", 10, datetime(2026, 11, 30, 23, 59, 59, 999999,
                                                           tzinfo=timezone.utc))
    _record(engine, u, "b", "upload_bytes", 20, datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc))
    ist = timezone(timedelta(hours=5, minutes=30))
    _record(engine, u, "c", "upload_bytes", 40, datetime(2026, 12, 1, 3, 0, tzinfo=ist))  # Nov UTC
    store = usage.UsageRepository(engine)

    nov = store.summary(u, now=datetime(2026, 11, 15, tzinfo=timezone.utc))
    dec = store.summary(u, now=datetime(2026, 12, 31, 23, 59, tzinfo=timezone.utc))
    assert nov["current_period"]["upload_bytes"].quantity == 50
    assert dec["current_period"]["upload_bytes"].quantity == 20
    assert nov["all_time"]["upload_bytes"].quantity == dec["all_time"]["upload_bytes"].quantity == 70
    assert dec["period"]["key"] == "2026-12"
    assert dec["period"]["start"] == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert dec["period"]["end"] == datetime(2027, 1, 1, tzinfo=timezone.utc)


def test_all_time_totals_and_breakdown(engine, repo, users):
    for vid, dur in (("t1", 60.0), ("t2", 30.5)):
        _job(repo, vid, users[0], duration=dur)
        repo.update_job_status(vid, "completed")
        cid = _clip(repo, vid, clip_id=f"clip-{vid}-0000001")
        repo.update_clip(cid, render_status="ready", output_path=f"/r/{vid}.mp4")
    usage.UsageRepository(engine).record_upload("t1", 1000)
    s = usage.UsageRepository(engine).summary(users[0], now=NOW)["all_time"]
    assert (s["job_completed"].quantity, s["job_completed"].event_count) == (2, 2)
    assert s["source_seconds_processed"].quantity == pytest.approx(90.5)
    assert s["clip_rendered"].quantity == 2 and s["upload_bytes"].quantity == 1000
    assert {k: m.unit for k, m in s.items()} == {
        "job_completed": "job", "source_seconds_processed": "second",
        "clip_rendered": "clip", "upload_bytes": "byte"}


def test_summary_is_isolated_between_users(engine, repo, users):
    _job(repo, "mine", users[0])
    _job(repo, "theirs", users[1], duration=999.0)
    repo.update_job_status("mine", "completed")
    repo.update_job_status("theirs", "completed")
    store = usage.UsageRepository(engine)
    a = store.summary(users[0], now=NOW)["all_time"]
    b = store.summary(users[1], now=NOW)["all_time"]
    assert a["source_seconds_processed"].quantity == 90.0
    assert b["source_seconds_processed"].quantity == 999.0
    assert store.summary("nobody", now=NOW)["all_time"]["job_completed"].event_count == 0


def test_usage_persists_across_restart(make_engine, engine, repo, users):
    _job(repo, "p1", users[0])
    repo.update_job_status("p1", "completed")
    engine.dispose()
    fresh = make_engine()
    init_db(fresh)
    s = usage.UsageRepository(fresh).summary(users[0], now=NOW)
    assert s["all_time"]["job_completed"].event_count == 1


def test_deleting_a_project_keeps_usage_history(engine, repo, users):
    _job(repo, "d1", users[0])
    repo.update_job_status("d1", "completed")
    assert repo.delete_job("d1") is True
    s = usage.UsageRepository(engine).summary(users[0], now=NOW)["all_time"]
    assert s["job_completed"].event_count == 1
    assert {r.video_id for r in _rows(engine)} == {None}


def test_events_hold_no_personal_or_content_data(engine, repo, users):
    _job(repo, "pii1", users[0])
    repo.update_job_status("pii1", "completed")
    with engine.connect() as conn:
        cols = [c for c in conn.execute(text("SELECT * FROM usage_events")).keys()]
        values = " ".join(str(v) for row in conn.execute(text("SELECT * FROM usage_events"))
                          for v in row)
    assert set(cols) == {"id", "user_id", "video_id", "kind", "quantity", "period",
                         "idempotency_key", "created_at"}
    assert "Private title" not in values and "youtu.be" not in values


def test_invalid_events_are_rejected():
    with pytest.raises(ValueError):
        usage._event("u", "made_up_kind", 1, None, "k", NOW)
    with pytest.raises(ValueError):
        usage._event("u", "upload_bytes", -1, None, "k", NOW)
    with pytest.raises(ValueError):
        usage._event("u", "upload_bytes", math.nan, None, "k", NOW)
    with pytest.raises(ValueError):
        usage._event("u", "upload_bytes", 1, None, "k" * 129, NOW)
