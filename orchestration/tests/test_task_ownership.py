"""Redis-based job ownership for Celery (D6), on fakeredis with real Lua.

Covers: atomic claim/acquire (no check-then-set), owner-checked renew and
release, cancel invalidating the whole previous run, heartbeat keeping a long
task's lock, fail-closed on heartbeat loss, crash recovery via lock expiry,
and the Celery task path (stale tasks skipped, no commits without ownership).
"""

from __future__ import annotations

import json
import threading
import time
import uuid

import fakeredis
import pytest

from infrastructure.database.repository import default_repository
from orchestration import task_ownership as to
from orchestration.celery_app import default_celery_app
from orchestration.local_pipeline import fresh_stages
from orchestration.tasks.base import HorizonTask
from orchestration.tasks.dispatch import dispatch_next


@pytest.fixture(autouse=True)
def redis_fake(monkeypatch):
    fake = fakeredis.FakeRedis()
    to.set_client(fake)
    monkeypatch.setattr(to, "LOCK_TTL_MS", 400)
    monkeypatch.setattr(to, "HEARTBEAT_SECONDS", 0.1)
    yield fake
    to.set_client(None)


def _job() -> str:
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "local", stages=fresh_stages())
    return vid


def _stage(vid, key):
    return {s["key"]: s for s in json.loads(default_repository.get_job(vid).stages_json)}[key]


# ── atomic scripts ────────────────────────────────────────────────────────────

def test_claim_is_refused_while_locked_and_changes_nothing():
    vid = _job()
    epoch = to.claim(vid)
    state, own = to.Ownership.acquire(vid, epoch, "t1")
    assert state == to.OWNED
    assert to.claim(vid) is None                    # refused: a task holds the job
    assert own.valid()                              # ...and the running task stays valid
    own.release()
    assert to.claim(vid) == epoch + 1


def test_simultaneous_claims_admit_exactly_one_run():
    vid, results, barrier = _job(), [], threading.Barrier(8)

    def go():
        barrier.wait()
        results.append(to.claim(vid))

    threads = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert results.count(None) == 7 and 1 in results    # the claim holds the job
    to.Ownership.hold(vid, 1).release()
    assert to.claim(vid) == 2 and to.is_current_epoch(vid, 2)


def test_claim_holds_the_job_until_its_task_takes_over_or_it_ends():
    vid = _job()
    epoch = to.claim(vid)
    hold = to.Ownership.hold(vid, epoch)
    assert to.is_locked(vid) and to.claim(vid) is None
    state, own = to.Ownership.acquire(vid, epoch, "t")   # the run's own task takes over
    assert state == to.OWNED
    hold.release()                                        # late release: no effect
    assert own.valid()
    own.release()
    assert not to.is_locked(vid)


def test_another_runs_task_cannot_take_over_a_dispatch_hold(redis_fake):
    vid = _job()
    epoch = to.claim(vid)
    redis_fake.set(to._keys(vid)[0], epoch + 1)           # pretend the run moved on
    assert to.Ownership.acquire(vid, epoch + 1, "other")[0] == to.BUSY


def test_acquire_checks_epoch_and_lock_in_one_step():
    vid = _job()
    old = to.claim(vid)
    to.Ownership.hold(vid, old).release()
    new = to.claim(vid)
    to.Ownership.hold(vid, new).release()
    assert to.Ownership.acquire(vid, old, "stale")[0] == to.STALE
    state, own = to.Ownership.acquire(vid, new, "a")
    assert state == to.OWNED
    assert to.Ownership.acquire(vid, new, "b")[0] == to.BUSY
    own.release()


def test_racing_acquires_for_one_run_yield_exactly_one_owner():
    vid, barrier, owners = _job(), threading.Barrier(16), []
    epoch = to.claim(vid)

    def go(i):
        barrier.wait()
        state, own = to.Ownership.acquire(vid, epoch, f"t{i}")
        if own:
            owners.append(own)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(16)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert len(owners) == 1
    owners[0].release()


def test_renew_and_release_only_by_the_owner(redis_fake):
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "owner")
    lock_key = to._keys(vid)[1]
    assert redis_fake.eval(to._RELEASE, 1, lock_key, "intruder:1") == 0
    assert redis_fake.eval(to._RENEW, 1, lock_key, "intruder:1", 1000) == 0
    assert redis_fake.exists(lock_key)
    own.release()
    assert not redis_fake.exists(lock_key)


# ── cancellation, heartbeat, crash ────────────────────────────────────────────

def test_cancel_invalidates_the_run_but_lock_holds_until_the_task_stops():
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "t")
    to.cancel(vid)
    assert not own.valid()                           # may not commit any more
    assert to.is_locked(vid) and to.claim(vid) is None  # no retry while it still runs
    own.release()
    assert to.claim(vid) is not None


def test_heartbeat_keeps_a_long_task_owned():
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "long")
    time.sleep(1.0)                                  # 2.5x the 400 ms TTL
    assert own.valid() and to.is_locked(vid)
    own.release()


def test_lost_lock_makes_the_task_fail_closed(redis_fake):
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "t")
    redis_fake.delete(to._keys(vid)[1])              # e.g. expired during a long pause
    assert own.lost.wait(2)
    assert not own.valid()
    own.release()


def test_redis_error_during_heartbeat_counts_as_loss(monkeypatch):
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "t")

    class Down:
        def eval(self, *a, **k):
            raise ConnectionError("redis down")

    monkeypatch.setattr(to, "client", lambda: Down())
    assert own.lost.wait(2) and not own.valid()


def test_one_failed_renewal_is_retried_while_the_lock_is_still_ours(redis_fake, monkeypatch):
    # Real run (cycle 5): a single Redis blip under CPU saturation discarded
    # finished transcriptions although the lock had most of its TTL left.
    vid = _job()
    state, own = to.Ownership.acquire(vid, to.claim(vid), "t")
    calls = []

    class Blip:
        def eval(self, *a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise ConnectionError("timeout")
            return redis_fake.eval(*a, **k)

    monkeypatch.setattr(to, "client", lambda: Blip())
    time.sleep(1.0)                                  # 2.5x the TTL
    assert len(calls) > 2 and not own.lost.is_set()
    monkeypatch.setattr(to, "client", lambda: redis_fake)
    assert own.valid()
    own.release()


def test_crashed_worker_frees_the_job_and_recovery_is_safe():
    vid = _job()
    epoch = to.claim(vid)
    state, own = to.Ownership.acquire(vid, epoch, "crashing")
    own._stop.set()                                  # worker dies: no heartbeat, no release
    time.sleep(0.6)
    assert not to.is_locked(vid)
    # Redelivered task of the same run resumes (recovery)...
    state, again = to.Ownership.acquire(vid, epoch, "redelivered")
    assert state == to.OWNED
    again.release()
    # ...but once a retry has started a new run, it is stale.
    new = to.claim(vid)
    assert to.Ownership.acquire(vid, epoch, "redelivered")[0] == to.STALE
    assert new == epoch + 1


# ── Celery task path ──────────────────────────────────────────────────────────

def _task(body, stage="normalization"):
    @default_celery_app.task(base=HorizonTask, bind=True, stage_name=stage, max_retries=0,
                             name=f"tests.ownership.{uuid.uuid4().hex[:8]}")
    def run(self, video_id, **_kw):
        return body(video_id)
    return run


def _apply(task, vid, epoch):
    return task.apply(kwargs={"video_id": vid}, headers={to.EPOCH_HEADER: epoch},
                      task_id=uuid.uuid4().hex).get()


def test_stale_task_does_nothing():
    vid = _job()
    old = to.claim(vid)
    to.Ownership.hold(vid, old).release()
    to.Ownership.hold(vid, to.claim(vid)).release()
    ran = []
    result = _apply(_task(lambda v: ran.append(v) or {"success": True}), vid, old)
    assert result["skipped"] and ran == []
    assert _stage(vid, "normalization")["status"] == "pending"


def test_current_task_commits_and_releases():
    vid = _job()
    epoch = to.claim(vid)
    _apply(_task(lambda v: {"success": True}), vid, epoch)
    assert _stage(vid, "normalization")["status"] == "completed"
    assert not to.is_locked(vid)


def test_task_that_loses_ownership_commits_nothing(monkeypatch):
    vid = _job()
    epoch = to.claim(vid)
    published = []
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    monkeypatch.setattr(nxt, "apply_async", lambda **kw: published.append(kw))
    monkeypatch.setattr(nxt, "delay", lambda **kw: published.append(kw))

    def body(v):
        to.cancel(v)                                 # cancelled while running
        dispatch_next(nxt, video_id=v)
        return {"success": True}

    monkeypatch.setattr("infrastructure.config.default_infra_config.TASK_MODE", "celery")
    _apply(_task(body), vid, epoch)
    assert published == []                           # next stage not dispatched
    assert _stage(vid, "normalization")["status"] == "running"   # completion not recorded
    assert default_repository.get_job(vid).status != "failed"    # cancel owns the outcome


def test_a_lost_lock_on_the_current_run_fails_the_job_so_it_can_be_retried(redis_fake):
    vid = _job()
    epoch = to.claim(vid)

    def body(v):
        redis_fake.delete(to._keys(v)[1])            # lock expired during a long stall
        return {"success": True}

    _apply(_task(body), vid, epoch)
    job = default_repository.get_job(vid)
    assert job.status == "failed" and "Retry the project" in job.error_message
    assert _stage(vid, "normalization")["status"] == "failed"


def test_a_task_killed_by_the_hard_time_limit_fails_the_job_so_it_can_be_retried():
    from celery.exceptions import TimeLimitExceeded

    vid = _job()
    default_repository.update_job_status(vid, "transcribing")

    def body(v):
        raise TimeLimitExceeded(3900)                # the worker killed the stage

    with pytest.raises(TimeLimitExceeded):
        _apply(_task(body, stage="transcription"), vid, to.claim(vid))
    job = default_repository.get_job(vid)
    assert job.status == "failed" and "took too long" in job.error_message
    assert _stage(vid, "transcription")["status"] == "failed"


def test_a_failure_the_task_already_reported_keeps_its_own_message():
    vid = _job()

    def body(v):
        default_repository.update_job_status(v, "failed", error_message="Transcription failed: x")
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        _apply(_task(body, stage="transcription"), vid, to.claim(vid))
    assert default_repository.get_job(vid).error_message == "Transcription failed: x"


def test_next_stage_carries_the_epoch(monkeypatch):
    vid = _job()
    epoch = to.claim(vid)
    published = []
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    monkeypatch.setattr(nxt, "apply_async", lambda **kw: published.append(kw))
    monkeypatch.setattr("infrastructure.config.default_infra_config.TASK_MODE", "celery")
    _apply(_task(lambda v: dispatch_next(nxt, video_id=v) or {"success": True}), vid, epoch)
    assert published == [{"kwargs": {"video_id": vid}, "headers": {to.EPOCH_HEADER: epoch}}]


def test_task_without_an_epoch_runs_as_before():
    vid = _job()
    ran = []
    _task(lambda v: ran.append(v) or {"success": True}).apply(kwargs={"video_id": vid})
    assert ran == [vid] and _stage(vid, "normalization")["status"] == "completed"


def test_dispatch_hold_renewal_is_owner_and_run_checked(redis_fake):
    vid = _job()
    epoch = to.claim(vid)
    hold = to.Ownership.hold(vid, epoch)
    time.sleep(1.0)                                       # 2.5x the TTL: renewed
    assert to.is_locked(vid) and not hold.lost.is_set()
    redis_fake.set(to._keys(vid)[1], f"dispatch:{epoch + 1}", px=5000)   # another run's hold
    assert hold.lost.wait(2)                              # renewal refused, not extended
    assert redis_fake.get(to._keys(vid)[1]) == f"dispatch:{epoch + 1}".encode()
    hold.release()                                        # must not delete the other run's hold
    assert redis_fake.exists(to._keys(vid)[1])


def test_cancel_marker_distinguishes_cancel_from_a_newer_claim():
    vid = _job()
    to.Ownership.hold(vid, to.claim(vid)).release()
    assert not to.last_change_was_cancel(vid)
    to.cancel(vid)
    assert to.last_change_was_cancel(vid)
    to.Ownership.hold(vid, to.claim(vid)).release()       # newer retry after the cancel
    assert not to.last_change_was_cancel(vid)


# ── fourth review: marker, floor, heartbeat lifecycle ─────────────────────────

def test_claim_clears_the_cancel_marker_and_respects_the_floor(redis_fake):
    vid = _job()
    to.Ownership.hold(vid, to.claim(vid)).release()
    to.cancel(vid)
    assert to.last_change_was_cancel(vid)
    to.Ownership.hold(vid, to.claim(vid)).release()      # newer retry after the cancel
    assert redis_fake.get(to._cancel_key(vid)) is None and not to.last_change_was_cancel(vid)
    redis_fake.delete(to._keys(vid)[0])                  # Redis lost the run counter
    assert to.claim(vid, floor=7) == 8                   # never re-issues a run the DB saw


def test_task_takes_over_while_the_api_heartbeat_is_running():
    vid = _job()
    epoch = to.claim(vid)
    hold = to.Ownership.hold(vid, epoch)
    state, own = to.Ownership.acquire(vid, epoch, "task")
    assert state == to.OWNED
    assert hold.lost.wait(2)                             # API renewal now refused...
    assert own.valid()                                   # ...without touching the task's lock
    hold.release()
    assert own.valid()
    own.release()


def test_heartbeat_stops_on_release_and_a_crash_frees_the_claim():
    vid = _job()
    hold = to.Ownership.hold(vid, to.claim(vid))
    hold.release()
    assert not hold._thread.is_alive() and not to.is_locked(vid)
    epoch = to.claim(vid)
    crashed = to.Ownership.hold(vid, epoch)
    crashed._stop.set()                                  # process dies: no renewal, no release
    crashed._thread.join(2)
    time.sleep(0.6)                                      # > the 400 ms test TTL
    assert not to.is_locked(vid) and to.claim(vid) == epoch + 1


# ── review findings 1-2: multi-worker stage hand-over and autoretry ───────────

def _celery(monkeypatch):
    monkeypatch.setattr("infrastructure.config.default_infra_config.TASK_MODE", "celery")


def _fresh_run(vid):
    epoch = to.claim(vid)
    to.Ownership.hold(vid, epoch).release()
    return epoch


def test_next_stage_runs_at_once_on_a_second_worker(monkeypatch):
    """Two worker processes, consecutive stages: the moment stage N publishes
    stage N+1, another process runs it. It must take ownership (not be dropped
    as 'busy'), because stage N committed and released first."""
    _celery(monkeypatch)
    vid = _job()
    epoch = _fresh_run(vid)
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    seen = {}

    def second_worker(kwargs, headers):
        seen["locked"] = to.is_locked(vid)
        seen["previous"] = _stage(vid, "normalization")["status"]
        t = threading.Thread(target=lambda: seen.setdefault(
            "result", nxt.apply(kwargs=kwargs, headers=headers, task_id=uuid.uuid4().hex).get()))
        t.start()
        t.join(10)

    monkeypatch.setattr(nxt, "apply_async", second_worker)
    _apply(_task(lambda v: dispatch_next(nxt, video_id=v) or {"success": True}), vid, epoch)
    assert seen["locked"] is False                       # published only after release
    assert seen["previous"] == "completed"               # ...and after stage N committed
    assert seen["result"]["success"] is True and not seen["result"].get("skipped")
    assert _stage(vid, "transcription")["status"] == "completed"
    assert not to.is_locked(vid)


def test_cancel_between_completion_and_publication_publishes_nothing(monkeypatch):
    from orchestration import stage_tracking

    _celery(monkeypatch)
    vid = _job()
    epoch = _fresh_run(vid)
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    published, real_record = [], stage_tracking.record
    monkeypatch.setattr(nxt, "apply_async", lambda **kw: published.append(kw))

    def record(video_id, key, event, **kw):
        out = real_record(video_id, key, event, **kw)
        if key == "normalization" and event == stage_tracking.COMPLETED:
            to.cancel(video_id)                          # user cancels right here
        return out

    monkeypatch.setattr(stage_tracking, "record", record)
    _apply(_task(lambda v: dispatch_next(nxt, video_id=v) or {"success": True}), vid, epoch)
    assert published == []
    assert _stage(vid, "normalization")["status"] == "completed" and not to.is_locked(vid)


def test_publication_failure_after_release_fails_the_job_recoverably(monkeypatch):
    _celery(monkeypatch)
    vid = _job()
    epoch = _fresh_run(vid)
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    state = {}

    def broken(**kw):
        state["locked"] = to.is_locked(vid)
        raise ConnectionError("broker down")

    monkeypatch.setattr(nxt, "apply_async", broken)
    result = _apply(_task(lambda v: dispatch_next(nxt, video_id=v) or {"success": True}), vid, epoch)
    job = default_repository.get_job(vid)
    assert state["locked"] is False
    assert result["success"] is True                     # the stage itself is not re-run
    assert job.status == "failed" and "Retry the project" in (job.error_message or "")
    assert _stage(vid, "normalization")["status"] == "completed" and not to.is_locked(vid)


def test_stage_that_failed_publishes_nothing(monkeypatch):
    _celery(monkeypatch)
    vid = _job()
    epoch = _fresh_run(vid)
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    published = []
    monkeypatch.setattr(nxt, "apply_async", lambda **kw: published.append(kw))
    _apply(_task(lambda v: dispatch_next(nxt, video_id=v) or {"success": False, "error": "x"}), vid, epoch)
    assert published == [] and _stage(vid, "normalization")["status"] == "failed"


def test_autoretry_starting_before_cleanup_keeps_its_lock():
    """Celery publishes the retry (same task id = same lock owner) before the
    failing attempt's cleanup runs; another process may already run it. The
    failing attempt must not delete the lock that attempt now relies on."""
    from celery.exceptions import Retry

    vid = _job()
    epoch = _fresh_run(vid)
    tid, box = uuid.uuid4().hex, {}

    @default_celery_app.task(base=HorizonTask, bind=True, stage_name="normalization",
                             max_retries=0, name=f"tests.ownership.{uuid.uuid4().hex[:8]}")
    def flaky(self, video_id, **_kw):
        state, box["retry"] = to.Ownership.acquire(video_id, epoch, self.request.id)
        raise Retry("transient")

    try:
        flaky.apply(kwargs={"video_id": vid}, headers={to.EPOCH_HEADER: epoch}, task_id=tid)
    except Retry:
        pass
    assert box["retry"] is not None and box["retry"].valid()
    assert to.client().get(to._keys(vid)[1]) == f"{tid}:{epoch}".encode()
    box["retry"].release()
    assert not to.is_locked(vid)


def test_crash_before_publication_then_redelivery_resumes_once(monkeypatch):
    """A worker dies mid-stage (no cleanup, nothing published). The same message
    redelivered (same task id) takes over at once; a different task of the same
    run must wait for the lock to expire. The next stage is published once."""
    _celery(monkeypatch)
    vid = _job()
    epoch = _fresh_run(vid)
    tid = uuid.uuid4().hex
    state, dead = to.Ownership.acquire(vid, epoch, tid)
    dead._stop.set()                                     # SIGKILL: no heartbeat, no release
    assert to.Ownership.acquire(vid, epoch, "other-task")[0] == to.BUSY
    nxt = _task(lambda v: {"success": True}, stage="transcription")
    published = []
    monkeypatch.setattr(nxt, "apply_async", lambda **kw: published.append(kw))
    task = _task(lambda v: dispatch_next(nxt, video_id=v) or {"success": True})
    result = task.apply(kwargs={"video_id": vid}, headers={to.EPOCH_HEADER: epoch}, task_id=tid).get()
    assert result["success"] is True and not result.get("skipped")
    assert len(published) == 1 and published[0]["headers"] == {to.EPOCH_HEADER: epoch}
    assert not to.is_locked(vid)
    state, late = to.Ownership.acquire(vid, epoch, "other-task")   # lock free again
    assert state == to.OWNED
    late.release()


def test_a_partial_render_still_publishes_export_of_the_rendered_clips(monkeypatch):
    """Real run, cycle 5: 2 of 5 clips rendered, the job moved to "exporting",
    and the export was never published, so the job stayed there forever."""
    from types import SimpleNamespace

    from orchestration.tasks import export as export_module
    from orchestration.tasks import rendering

    _celery(monkeypatch)
    vid = _job()
    default_repository.update_job_status(vid, "rendering")
    clips = [{"clip_id": uuid.uuid4().hex[:16], "rank": i + 1, "start_time": 10.0 * i,
              "end_time": 10.0 * i + 8, "engagement_score": 0.5, "transcript_excerpt": "x",
              "reasons": [], "segment_indices": [i], "ranking_metadata": {}} for i in range(2)]
    default_repository.save_clip_candidates(vid, clips)
    for name, value in {"_find_source_artifact": lambda a: "/src.mp4",
                        "_load_render_transcript": lambda v, a: None,
                        "_project_caption_style": lambda v: None,
                        "_editable_clip_from_record": lambda record, *a, **k: record,
                        "_quality_gate": lambda *a: None,
                        "_persist_rendering_evidence": lambda **k: (False, False)}.items():
        monkeypatch.setattr(rendering, name, value)
    outcomes = iter([(True, "/out/a.mp4", None), (False, None, "ffmpeg failed")])
    monkeypatch.setattr(rendering.default_render_orchestrator, "render_clip", lambda **k: SimpleNamespace(
        **dict(zip(("success", "output_path", "error"), next(outcomes))), duration_ms=1.0, output_size_bytes=1))
    published = []
    monkeypatch.setattr(export_module.export_clips, "apply_async", lambda **kw: published.append(kw))

    result = rendering.render_clips.apply(kwargs={"video_id": vid}, headers={to.EPOCH_HEADER: _fresh_run(vid)},
                                          task_id=uuid.uuid4().hex).get()

    assert result["success"] is True and (result["rendered_count"], result["failed_count"]) == (1, 1)
    assert [p["kwargs"]["clip_ids"] for p in published] == [[clips[0]["clip_id"]]]
    assert default_repository.get_job(vid).status == "exporting"
    failed = {c.clip_id: c for c in default_repository.get_clip_candidates(vid)}[clips[1]["clip_id"]]
    assert failed.render_status == "failed" and failed.render_error == "ffmpeg failed"
