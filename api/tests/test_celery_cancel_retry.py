"""Celery-mode cancel and retry through the API with Redis ownership (D6)."""

from __future__ import annotations

import json
import threading
import uuid

import fakeredis
import pytest

import api.services.job_service as js
from api.services.job_service import RetryRejected, default_job_service
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from orchestration import task_ownership as to
from orchestration.celery_app import default_celery_app
from orchestration.local_pipeline import fresh_stages


@pytest.fixture
def celery_redis(monkeypatch):
    fake = fakeredis.FakeRedis()
    to.set_client(fake)
    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    published = []
    monkeypatch.setattr(default_celery_app, "send_task",
                        lambda name, *a, **kw: published.append(kw.get("headers")))
    yield published
    to.set_client(None)


def _job(owner, status="failed") -> str:
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local", stages=fresh_stages(), status=status, owner_id=owner)
    return vid


def test_retry_refused_while_a_task_holds_the_job_changes_nothing(client, celery_redis):
    vid = _job(client.user["id"])
    epoch = to.claim(vid)
    state, own = to.Ownership.acquire(vid, epoch, "running")
    before = default_repository.get_job(vid)

    r = client.post(f"/api/v1/jobs/{vid}/retry")
    assert r.status_code == 409 and "still stopping" in r.json()["error"]["message"]
    after = default_repository.get_job(vid)
    assert (after.status, after.stages_json, after.config_json) == (
        before.status, before.stages_json, before.config_json)
    assert to.is_current_epoch(vid, epoch) and own.valid()   # running task not invalidated
    own.release()


def test_retry_claims_a_new_run_and_publishes_its_epoch(client, celery_redis):
    vid = _job(client.user["id"])
    assert client.post(f"/api/v1/jobs/{vid}/retry").status_code == 200
    assert celery_redis == [{to.EPOCH_HEADER: 1}] and to.is_current_epoch(vid, 1)


def test_cancel_during_retry_makes_the_published_task_stale(client, celery_redis):
    vid = _job(client.user["id"])
    assert client.post(f"/api/v1/jobs/{vid}/retry").status_code == 200
    published_epoch = celery_redis[-1][to.EPOCH_HEADER]
    assert client.delete(f"/api/v1/jobs/{vid}").status_code in (200, 204)
    assert to.Ownership.acquire(vid, published_epoch, "late")[0] == to.STALE


def test_simultaneous_retries_leave_exactly_one_runnable_run(client, celery_redis):
    vid = _job(client.user["id"])
    barrier, outcomes = threading.Barrier(2), []

    def go():
        barrier.wait()
        try:
            default_job_service.retry_job(vid)
            outcomes.append("ok")
        except (RetryRejected, ValueError) as exc:
            outcomes.append(type(exc).__name__)

    threads = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert "ok" in outcomes
    epochs = [h[to.EPOCH_HEADER] for h in celery_redis]
    runnable = []
    for e in epochs:
        state, own = to.Ownership.acquire(vid, e, f"t{e}")
        if own:
            runnable.append(e)
            own.release()
    assert len(runnable) == 1 and runnable[0] == max(epochs)


def test_publish_failure_is_reported_and_does_not_block_the_next_retry(client, celery_redis, monkeypatch):
    vid = _job(client.user["id"])

    def broken(*a, **kw):
        raise ConnectionError("broker down")

    monkeypatch.setattr(default_celery_app, "send_task", broken)
    r = client.post(f"/api/v1/jobs/{vid}/retry")
    assert r.status_code == 503
    job = client.get(f"/api/v1/jobs/{vid}").json()
    assert job["status"] == "failed" and job["error_code"] == "dispatch_broker_unavailable"
    assert not to.is_locked(vid)
    monkeypatch.setattr(default_celery_app, "send_task", lambda *a, **kw: None)
    assert client.post(f"/api/v1/jobs/{vid}/retry").status_code == 200


def test_lock_taken_between_check_and_claim_leaves_the_job_untouched(client, celery_redis, monkeypatch):
    """Race: the cheap 'is it locked?' check passes, then a task takes the job
    before the retry claims. The atomic claim must refuse BEFORE the job row is
    reset, so the running task's job is not clobbered or invalidated."""
    from api.services.submission_service import default_submission_service
    from orchestration.local_pipeline import SubmitResult

    vid = _job(client.user["id"])
    epoch = to.claim(vid)
    owner = {}

    def racing_preflight(video_id):
        state, owner["own"] = to.Ownership.acquire(video_id, epoch, "won-the-race")
        return SubmitResult(True)              # the check saw no lock

    monkeypatch.setattr(default_submission_service, "preflight", racing_preflight)
    before = default_repository.get_job(vid)
    r = client.post(f"/api/v1/jobs/{vid}/retry")
    assert r.status_code == 409
    after = default_repository.get_job(vid)
    assert (after.status, after.stages_json, after.error_message) == (
        before.status, before.stages_json, before.error_message)
    assert owner["own"].valid()
    owner["own"].release()


# ── deterministic interleavings (final concurrency review) ────────────────────

def _published_epochs(published):
    return [h[to.EPOCH_HEADER] for h in published]


def test_older_retry_cannot_reset_after_a_newer_retry_published(client, celery_redis, monkeypatch):
    """Race 1: retry A claims, retry B runs to completion, then A resets.
    Only one retry may reset the row and publish, and it must be the current run."""
    import api.services.job_service as js

    vid = _job(client.user["id"])
    real_archive, nested = js.archive_attempt, []

    def archive(job, config, reason):
        if not nested:                       # A has claimed; B runs to completion now
            nested.append("B")
            try:
                default_job_service.retry_job(vid)
                nested.append("B-ok")
            except RetryRejected as exc:
                nested.append(exc.reason)
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    default_job_service.retry_job(vid)       # retry A
    epochs = _published_epochs(celery_redis)
    assert len(epochs) == 1 and to.is_current_epoch(vid, epochs[0])
    job = default_repository.get_job(vid)
    assert job.status == "queued"
    assert len(js.history_of(json.loads(job.config_json))) == 1   # reset exactly once
    assert not to.is_locked(vid)


def test_cancel_slipping_in_before_the_reset_is_not_overwritten(client, celery_redis, monkeypatch):
    """Race 2 (literal order): retry claims, a cancel invalidates the run and
    marks the job cancelled, then the retry would reset it to queued."""
    import api.services.job_service as js

    vid = _job(client.user["id"])
    real_archive = js.archive_attempt

    def archive(job, config, reason):
        to.cancel(vid)
        default_repository.update_job(vid, status="cancelled", current_stage="cancelled")
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)
    assert default_repository.get_job(vid).status == "cancelled"
    assert all(not to.is_current_epoch(vid, e) for e in _published_epochs(celery_redis))
    assert not to.is_locked(vid)


def test_cancel_during_a_failing_publish_stays_cancelled(client, celery_redis, monkeypatch):
    """Race 2 (failure path): the user cancels while the publish is in flight,
    then it fails. The retry must not overwrite 'cancelled' with 'failed'."""
    vid = _job(client.user["id"])

    def broken(*a, **kw):
        assert default_job_service.cancel_job(vid) is True        # job is 'queued' now
        raise ConnectionError("broker down")

    monkeypatch.setattr(default_celery_app, "send_task", broken)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)
    assert default_repository.get_job(vid).status == "cancelled"
    assert not to.is_locked(vid)


def test_cancel_after_reset_then_successful_publish_is_consistent(client, celery_redis, monkeypatch):
    """Race 2 (success path): cancel lands between reset and publish. The job
    ends cancelled and whatever was published is stale."""
    vid = _job(client.user["id"])
    real_check = js._check_still_current

    def reset(video_id):
        default_job_service.cancel_job(video_id)

    monkeypatch.setattr(js, "_check_still_current",
                        lambda v, *rest: (reset(v), real_check(v, *rest))[-1])
    try:
        default_job_service.retry_job(vid)
    except RetryRejected:
        pass
    assert default_repository.get_job(vid).status == "cancelled"
    for e in _published_epochs(celery_redis):
        assert to.Ownership.acquire(vid, e, "late")[0] == to.STALE
    assert not to.is_locked(vid)


def test_cancel_invalidates_the_run_before_writing_cancelled(client, celery_redis, monkeypatch):
    """The ordering the retry's re-check relies on: by the time 'cancelled' is
    written, the run has already moved on."""
    vid = _job(client.user["id"], status="queued")
    epoch = to.claim(vid)
    to.Ownership.hold(vid, epoch).release()
    seen, real_update = [], default_repository.update_job

    def update(video_id, **kw):
        if kw.get("status") == "cancelled":
            seen.append(to.is_current_epoch(video_id, epoch))
        return real_update(video_id, **kw)

    monkeypatch.setattr(default_repository, "update_job", update)
    assert default_job_service.cancel_job(vid) is True
    assert seen == [False]


def test_new_submission_releases_its_claim(client, celery_redis):
    from api.services.submission_service import default_submission_service

    vid = _job(client.user["id"], status="queued")
    assert default_submission_service.dispatch_with_reason(vid)
    assert celery_redis == [{to.EPOCH_HEADER: 1}] and not to.is_locked(vid)


# ── expired dispatch hold / stale-run handling (third review) ─────────────────

def _expire_hold(vid):
    """Simulate the dispatch hold expiring while its retry is paused."""
    to.client().delete(to._keys(vid)[1])


def test_retry_paused_past_its_hold_cannot_overwrite_a_newer_retry(client, celery_redis, monkeypatch):
    """A claims run 1 and pauses; its hold expires; B claims run 2, resets and
    publishes; A resumes. A must write nothing and publish nothing."""
    import api.services.job_service as js

    vid = _job(client.user["id"])
    real_archive, seen = js.archive_attempt, []

    def archive(job, config, reason):
        if not seen:
            seen.append("A paused")
            _expire_hold(vid)
            default_job_service.retry_job(vid)          # retry B, start to finish
            seen.append(json.loads(default_repository.get_job(vid).config_json))
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)              # retry A resumes
    job = default_repository.get_job(vid)
    assert job.status == "queued" and json.loads(job.config_json) == seen[1]   # B's state intact
    assert _published_epochs(celery_redis) == [2] and to.is_current_epoch(vid, 2)


def test_stale_retry_restores_cancelled_only_after_a_real_cancel(client, celery_redis, monkeypatch):
    """A resets; the user cancels; B retries (claims run 3) and resets; A then
    notices it is stale. The newer run moved the epoch, not the cancel, so A
    must not write 'cancelled' over B's queued job."""
    vid = _job(client.user["id"])
    real_check, state = js._check_still_current, {}

    def reset(video_id):
        if not state:
            state["a"] = True
            assert default_job_service.cancel_job(video_id) is True
            _expire_hold(video_id)                      # A frozen past its hold
            default_job_service.retry_job(video_id)     # retry B
            state["b"] = default_repository.get_job(video_id).config_json

    monkeypatch.setattr(js, "_check_still_current",
                        lambda v, *rest: (reset(v), real_check(v, *rest))[-1])
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)              # retry A
    job = default_repository.get_job(vid)
    assert job.status == "queued" and job.config_json == state["b"]
    assert to.is_current_epoch(vid, _published_epochs(celery_redis)[-1])


def test_stale_retry_with_failing_publish_does_not_overwrite_a_newer_retry(client, celery_redis, monkeypatch):
    """A's publish is in flight; the user cancels and B retries successfully;
    then A's publish fails. A must not write 'failed' (or 'cancelled')."""
    vid = _job(client.user["id"])
    calls, state = [], {}
    real_send = default_celery_app.send_task

    def send(name, *a, **kw):
        calls.append(kw.get("headers"))
        if len(calls) == 1:                              # A's publish
            assert default_job_service.cancel_job(vid) is True
            _expire_hold(vid)                            # A frozen past its hold
            default_job_service.retry_job(vid)           # B publishes (call 2)
            state["b"] = default_repository.get_job(vid).config_json
            raise ConnectionError("broker down")
        return real_send(name, *a, **kw)

    monkeypatch.setattr(default_celery_app, "send_task", send)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)
    job = default_repository.get_job(vid)
    assert job.status == "queued" and job.config_json == state["b"]


def test_dispatch_hold_is_renewed_while_the_retry_works(client, celery_redis, monkeypatch):
    """A slow but live retry keeps its hold: a second retry is refused."""
    import time
    import api.services.job_service as js

    monkeypatch.setattr(to, "LOCK_TTL_MS", 300)
    monkeypatch.setattr(to, "HEARTBEAT_SECONDS", 0.05)
    vid = _job(client.user["id"])
    real_archive, seen = js.archive_attempt, []

    def archive(job, config, reason):
        if not seen:
            seen.append("A")
            time.sleep(0.9)                              # 3x the TTL
            try:
                default_job_service.retry_job(vid)
                seen.append("B ran")
            except RetryRejected as exc:
                seen.append(exc.reason)
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    default_job_service.retry_job(vid)
    assert seen == ["A", "previous_run_stopping"] and _published_epochs(celery_redis) == [1]
    assert not to.is_locked(vid)


def test_two_superseded_retries_never_leave_the_job_stuck_queued(client, celery_redis, monkeypatch):
    """A claims run 1 and freezes past its hold; B (having read the row before
    A's reset) claims run 2 and pauses; A resets and resumes; B resumes.
    A was superseded by a claim, not a cancel: the job must end 'failed'
    (retryable), not 'cancelled' and not stuck in 'queued' with no task."""
    import api.services.job_service as js

    vid = _job(client.user["id"])
    real_archive, calls, outcome = js.archive_attempt, [], {}
    b_claimed, a_done = threading.Event(), threading.Event()

    def run_b():
        try:
            default_job_service.retry_job(vid)
            outcome["b"] = "ok"
        except RetryRejected as exc:
            outcome["b"] = exc.reason

    tb = threading.Thread(target=run_b)

    def archive(job, config, reason):
        calls.append(1)
        if len(calls) == 1:                      # A, after its claim
            _expire_hold(vid)
            tb.start()
            assert b_claimed.wait(5)
        elif len(calls) == 2:                    # B, after its claim
            b_claimed.set()
            assert a_done.wait(5)
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    with pytest.raises(RetryRejected) as exc:
        default_job_service.retry_job(vid)
    a_done.set()
    tb.join(10)
    assert exc.value.reason == "superseded" and outcome["b"] == "superseded"
    job = default_repository.get_job(vid)
    assert job.status == "failed" and celery_redis == []
    assert not to.is_locked(vid)
    assert client.post(f"/api/v1/jobs/{vid}/retry").status_code == 200   # recoverable


# ── fourth review: run-bound database fence ───────────────────────────────────

def test_stale_run_with_a_fresh_snapshot_cannot_write(client, celery_redis):
    """Exact sequence: A claims run 1; B claims run 2 and writes; A reads B's
    latest config and tries to write with it. Fresh snapshot, still refused."""
    vid = _job(client.user["id"])
    a = to.claim(vid)
    _expire_hold(vid)                                    # A frozen past its hold
    default_job_service.retry_job(vid)                   # B: run 2, writes, publishes
    latest = default_repository.get_job(vid).config_json
    assert js._run_of(latest) == 2 and _published_epochs(celery_redis) == [2]
    for fields in ({"status": "failed"}, {"status": "cancelled"},
                   {"status": "queued", "config": {"run_epoch": 1}}):
        assert not js._fenced_write(vid, latest, a, **fields)
    job = default_repository.get_job(vid)
    assert job.status == "queued" and job.config_json == latest
    assert js._fenced_write(vid, latest, 2, status="queued")   # the current run may


def test_stale_retry_cannot_reset_renders_of_a_newer_run(client, celery_redis, monkeypatch):
    """A resets the row, then freezes; the user cancels, B retries and B's task
    renders a clip; A resumes. A must not reset that clip's render."""
    from infrastructure.lifecycle.job_tracker import default_job_tracker

    vid = _job(client.user["id"])
    clip_id = uuid.uuid4().hex[:16]
    default_job_tracker.save_clip_candidates(vid, [{
        "clip_id": clip_id, "rank": 1, "start_time": 1.0, "end_time": 9.0,
        "engagement_score": 0.5, "transcript_excerpt": "x", "reasons": ["t"],
        "caption_style": "default", "profile": "tiktok"}])
    real_cas, state = default_repository.update_job_if_config, {}

    def cas(video_id, expected, **kw):
        applied = real_cas(video_id, expected, **kw)
        if applied and kw.get("status") == "queued" and not state:   # A's reset just landed
            state["a"] = True
            _expire_hold(video_id)
            assert default_job_service.cancel_job(video_id) is True
            default_job_service.retry_job(video_id)                  # B
            default_repository.update_clip(clip_id, render_status="ready")   # B's task
            state["b"] = default_repository.get_job(video_id).config_json
        return applied

    monkeypatch.setattr(default_repository, "update_job_if_config", cas)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)                           # A resumes
    assert default_repository.get_clip(clip_id).render_status == "ready"
    job = default_repository.get_job(vid)
    assert job.status == "queued" and job.config_json == state["b"]


def test_every_retry_write_is_stamped_with_its_run(client, celery_redis, monkeypatch):
    vid = _job(client.user["id"])
    default_job_service.retry_job(vid)
    assert js._run_of(default_repository.get_job(vid).config_json) == 1

    def broken(*a, **kw):
        raise ConnectionError("broker down")

    default_repository.update_job(vid, status="failed")
    monkeypatch.setattr(default_celery_app, "send_task", broken)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)
    assert js._run_of(default_repository.get_job(vid).config_json) == 2


def test_retry_after_redis_lost_its_counter_still_works(client, celery_redis):
    """The run stamp in the database is the floor for the next claim."""
    vid = _job(client.user["id"])
    default_job_service.retry_job(vid)
    default_repository.update_job(vid, status="failed")
    to.client().flushall()                                           # Redis data lost
    assert client.post(f"/api/v1/jobs/{vid}/retry").status_code == 200
    assert _published_epochs(celery_redis)[-1] == 2


def test_unexpected_error_mid_retry_stops_the_heartbeat_and_frees_the_claim(client, celery_redis, monkeypatch):
    vid = _job(client.user["id"])

    def boom(*a, **kw):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(js, "archive_attempt", boom)
    with pytest.raises(RuntimeError):
        default_job_service.retry_job(vid)
    assert not to.is_locked(vid)
    assert not [t for t in threading.enumerate()
                if t.name == f"heartbeat-{vid[:8]}" and t.is_alive()]
    assert default_repository.get_job(vid).status == "failed"        # nothing written


def test_refused_stale_reset_leaves_the_newer_runs_renders_alone(client, celery_redis, monkeypatch):
    """A pauses before its reset; B runs and its task renders a clip; A's
    reset is refused by the fence and must not touch the clips either."""
    from infrastructure.lifecycle.job_tracker import default_job_tracker

    vid = _job(client.user["id"])
    clip_id = uuid.uuid4().hex[:16]
    default_job_tracker.save_clip_candidates(vid, [{
        "clip_id": clip_id, "rank": 1, "start_time": 1.0, "end_time": 9.0,
        "engagement_score": 0.5, "transcript_excerpt": "x", "reasons": ["t"],
        "caption_style": "default", "profile": "tiktok"}])
    real_archive, seen = js.archive_attempt, []

    def archive(job, config, reason):
        if not seen:
            seen.append("A paused")
            _expire_hold(vid)
            default_job_service.retry_job(vid)                       # B
            default_repository.update_clip(clip_id, render_status="ready")   # B's task
        return real_archive(job, config, reason=reason)

    monkeypatch.setattr(js, "archive_attempt", archive)
    with pytest.raises(RetryRejected):
        default_job_service.retry_job(vid)
    assert default_repository.get_clip(clip_id).render_status == "ready"
