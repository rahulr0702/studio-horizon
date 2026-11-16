"""Stuck-job reconciler (cycle 5): a job no task will ever advance is ended and
retried a bounded number of times, without ever touching a job something still
holds or a job whose message waits in a queue."""

from __future__ import annotations

import json
import uuid

import fakeredis
import pytest

from api.services import stuck_jobs
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from orchestration import task_ownership as to
from orchestration.local_pipeline import fresh_stages


@pytest.fixture
def redis(monkeypatch):
    fake = fakeredis.FakeRedis()
    to.set_client(fake)
    monkeypatch.setattr(cfg, "TASK_MODE", "celery")
    monkeypatch.setattr(stuck_jobs, "STUCK_AFTER_SECONDS", -1)      # every job counts as idle
    yield fake
    to.set_client(None)


@pytest.fixture
def retried(monkeypatch):
    calls = []
    from api.services import job_service

    monkeypatch.setattr(job_service.default_job_service, "retry_job", lambda vid: calls.append(vid))
    return calls


def _owner() -> str:
    from datetime import datetime, timezone

    from infrastructure.auth import passwords
    from infrastructure.database.users import UserRepository

    return UserRepository(default_repository._engine).create_user(
        email=f"stuck-{uuid.uuid4().hex[:8]}@example.test", password_hash=passwords.hash_password("pw-for-tests-1"),
        terms_accepted_at=datetime.now(timezone.utc)).id


def _job(status="rendering", owner="new", config=None) -> str:
    owner = _owner() if owner == "new" else owner
    vid = uuid.uuid4().hex
    default_repository.create_job(vid, "youtube", source_url="https://youtu.be/x", owner_id=owner,
                                  stages=fresh_stages(), config=config or {})
    default_repository.update_job(vid, status=status)
    return vid


def _ours(outcome, *vids):
    return {v: outcome.get(v) for v in vids}


def test_a_job_nothing_holds_is_ended_and_retried(redis, retried):
    vid = _job("rendering")
    before = int(redis.get(to._keys(vid)[0]) or 0)
    assert _ours(stuck_jobs.reconcile(), vid) == {vid: "retried"}
    job = default_repository.get_job(vid)
    config = json.loads(job.config_json)
    assert job.status == "failed" and "Retrying automatically" in job.error_message
    assert config["auto_recoveries"] == 1 and config["failure_code"] == "interrupted"
    assert vid in retried
    assert int(redis.get(to._keys(vid)[0])) > before          # old run's messages are now stale
    assert not to.is_locked(vid)                               # the reconciler's hold is released


def test_a_job_whose_task_holds_the_lock_is_left_alone(redis, retried):
    vid = _job("transcribing")
    redis.set(to._keys(vid)[1], "task:1", px=60_000)
    assert vid not in stuck_jobs.reconcile()
    assert default_repository.get_job(vid).status == "transcribing" and vid not in retried


def test_a_job_whose_message_waits_in_a_queue_is_left_alone(redis, retried):
    vid = _job("rendering")
    redis.rpush("horizon.rendering", json.dumps({"headers": {"kwargsrepr": f"{{'video_id': '{vid}'}}"}}))
    assert vid not in stuck_jobs.reconcile()
    assert default_repository.get_job(vid).status == "rendering"


def test_a_recently_updated_job_is_left_alone(redis, retried, monkeypatch):
    monkeypatch.setattr(stuck_jobs, "STUCK_AFTER_SECONDS", 3600)
    vid = _job("rendering")
    assert vid not in stuck_jobs.reconcile()


def test_retries_are_bounded(redis, retried):
    vid = _job("rendering", config={"auto_recoveries": stuck_jobs.MAX_AUTO_RECOVERIES})
    assert _ours(stuck_jobs.reconcile(), vid) == {vid: "failed"}
    job = default_repository.get_job(vid)
    assert job.status == "failed" and "Retry the project" in job.error_message and vid not in retried


def test_an_old_job_is_ended_but_not_rerun(redis, retried, monkeypatch):
    monkeypatch.setattr(cfg, "RECOVERY_MAX_AGE_HOURS", 24.0)
    monkeypatch.setattr(stuck_jobs, "_idle_seconds", lambda job: 3 * 86400.0)   # untouched for 3 days
    vid = _job("transcribing")
    assert _ours(stuck_jobs.reconcile(), vid) == {vid: "failed"}
    assert vid not in retried


def test_unowned_rows_are_not_touched(redis, retried):
    vid = _job("rendering", owner=None)
    assert vid not in stuck_jobs.reconcile()                    # not touched, not reported
    assert default_repository.get_job(vid).status == "rendering"


def test_local_mode_does_nothing(redis, retried, monkeypatch):
    monkeypatch.setattr(cfg, "TASK_MODE", "local")
    vid = _job("rendering")
    assert stuck_jobs.reconcile() == {}
    assert default_repository.get_job(vid).status == "rendering"
