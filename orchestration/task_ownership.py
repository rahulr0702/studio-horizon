"""Which Celery task may work on, and commit results for, a job (D6).

Two Redis keys per job (no database migration), on the broker Redis:

``reeliq:job:<id>:epoch``  The run number. Every new run (submit, retry) and
    every cancel increments it. A task carries the epoch it was published for
    (Celery header ``reeliq_epoch``); only tasks of the current epoch may
    commit. Cancelling therefore invalidates every task of the previous run.

``reeliq:job:<id>:lock``  Held by the one process physically working on the
    job (value ``<task_id>:<epoch>``), 60 s TTL renewed every 20 s by a
    heartbeat. A crashed worker frees it within 60 s. Renewal checks only the
    owner, not the epoch: a cancelled task keeps the lock until it really
    stops, so a retry can never overlap its file writes. Retry is refused
    while the lock exists.

Every decision is a Lua script, executed atomically by Redis:
  CLAIM    new run: refuse if locked, else INCR epoch (never below the
           run the database last saw), clear the cancel marker, and hold the lock as
           ``dispatch:<epoch>`` while the API resets the row and publishes
           (renewed by the same heartbeat, owner-checked; the owner string
           names the run), so a second retry cannot interleave. The database
           writes are also compare-and-set, so even a retry frozen past its
           hold cannot overwrite a newer one.
  CANCEL   INCR epoch and record it as ``...:cancelled``, so a stale retry
           can tell "cancelled" apart from "superseded by a newer retry".
  ACQUIRE  task start: epoch must be current AND lock free (or held by its
           own run's dispatch, which it takes over)        (no check-then-set)
  RENEW / RELEASE / VERIFY: owner-checked
Workers fail closed: if a heartbeat cannot renew (lock lost, Redis down) or the
epoch moved on, the task commits nothing: no stage completion, no next stage.
Without a Redis broker (local mode, unit tests) ownership is disabled and
everything behaves as before.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

LOCK_TTL_MS = 60_000
HEARTBEAT_SECONDS = 20.0
EPOCH_HEADER = "reeliq_epoch"

STALE, BUSY, OWNED = "stale", "busy", "owned"

_CLAIM = """
if redis.call('EXISTS', KEYS[2]) == 1 then return -1 end
local epoch = redis.call('INCR', KEYS[1])
local floor = tonumber(ARGV[2])
if epoch <= floor then
  epoch = floor + 1
  redis.call('SET', KEYS[1], epoch)
end
redis.call('DEL', KEYS[3])
redis.call('SET', KEYS[2], 'dispatch:' .. epoch, 'PX', ARGV[1])
return epoch
"""
_ACQUIRE = """
local current = redis.call('GET', KEYS[1]) or '0'
if current ~= ARGV[1] then return -1 end
local holder = redis.call('GET', KEYS[2])
if holder and holder ~= ARGV[2] and holder ~= ('dispatch:' .. ARGV[1]) then return 0 end
redis.call('SET', KEYS[2], ARGV[2], 'PX', ARGV[3])
return 1
"""
_RENEW = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('PEXPIRE', KEYS[1], ARGV[2]) end
return 0
"""
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""
_CANCEL = """
local epoch = redis.call('INCR', KEYS[1])
redis.call('SET', KEYS[2], epoch)
return epoch
"""
_VERIFY = """
local current = redis.call('GET', KEYS[1]) or '0'
if current == ARGV[1] and redis.call('GET', KEYS[2]) == ARGV[2] then return 1 end
return 0
"""

_client = None
_client_lock = threading.Lock()


def set_client(client) -> None:
    """Use ``client`` (tests: fakeredis); ``None`` re-reads the broker URL."""
    global _client
    _client = client


def client():
    """Redis client for the broker, or None when the broker is not Redis."""
    global _client
    if _client is None:
        from infrastructure.config import default_infra_config as cfg

        url = str(cfg.CELERY_BROKER_URL or "")
        if not url.startswith(("redis://", "rediss://")):
            return None
        with _client_lock:
            if _client is None:
                import redis

                _client = redis.Redis.from_url(url, socket_timeout=5, socket_connect_timeout=5)
    return _client


def _keys(video_id: str) -> tuple[str, str]:
    return f"reeliq:job:{video_id}:epoch", f"reeliq:job:{video_id}:lock"


def is_locked(video_id: str) -> bool:
    r = client()
    return bool(r and r.exists(_keys(video_id)[1]))


def claim(video_id: str, floor: int = 0) -> int | None:
    """Start a new run: the new epoch, or None if a task still holds the job.
    A refused claim changes nothing, so it cannot invalidate a running task.
    ``floor`` is the newest run the database has recorded: the new run is
    always above it, even if Redis lost the counter."""
    r = client()
    if r is None:
        return 0
    result = int(r.eval(_CLAIM, 3, *_keys(video_id), _cancel_key(video_id),
                        LOCK_TTL_MS, int(floor)))
    return None if result < 0 else result


def _cancel_key(video_id: str) -> str:
    return f"reeliq:job:{video_id}:cancelled"


def cancel(video_id: str) -> int | None:
    """Invalidate every task of the current run (they can no longer commit)."""
    r = client()
    if r is None:
        return None
    return int(r.eval(_CANCEL, 2, _keys(video_id)[0], _cancel_key(video_id)))


def last_change_was_cancel(video_id: str) -> bool:
    """True when the current run number was produced by a cancel, not by a
    newer submit/retry (both keys read atomically with MGET)."""
    r = client()
    if r is None:
        return False
    epoch, cancelled = r.mget(_keys(video_id)[0], _cancel_key(video_id))
    return cancelled is not None and cancelled == epoch


def is_current_epoch(video_id: str, epoch: int) -> bool:
    r = client()
    if r is None:
        return True
    return (r.get(_keys(video_id)[0]) or b"0").decode() == str(epoch)


@dataclass
class Ownership:
    """A task's hold on a job, with a heartbeat that fails closed."""

    video_id: str
    epoch: int
    owner: str
    lost: threading.Event = field(default_factory=threading.Event)
    # Next stages queued by dispatch_next; published by HorizonTask after release.
    pending: list = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None

    @classmethod
    def acquire(cls, video_id: str, epoch: int, task_id: str) -> tuple[str, Ownership | None]:
        r = client()
        owner = f"{task_id}:{epoch}"
        result = int(r.eval(_ACQUIRE, 2, *_keys(video_id), str(epoch), owner, LOCK_TTL_MS))
        if result < 0:
            return STALE, None
        if result == 0:
            return BUSY, None
        return OWNED, cls(video_id, epoch, owner)._start()

    @classmethod
    def hold(cls, video_id: str, epoch: int) -> Ownership:
        """Keep the API's dispatch hold from ``claim`` alive until ``release``.
        Renewal is owner-checked against ``dispatch:<epoch>``: it extends only
        this run's hold and stops once the run's task takes the lock over."""
        return cls(video_id, epoch, f"dispatch:{epoch}")._start()

    def _start(self) -> Ownership:
        self._thread = threading.Thread(target=self._beat, daemon=True,
                                        name=f"heartbeat-{self.video_id[:8]}")
        self._thread.start()
        return self

    def _beat(self) -> None:
        lock_key = _keys(self.video_id)[1]
        last_ok, wait = time.monotonic(), HEARTBEAT_SECONDS
        while not self._stop.wait(wait):
            error = None
            try:
                renewed = int(client().eval(_RENEW, 1, lock_key, self.owner, LOCK_TTL_MS))
            except Exception as exc:  # noqa: BLE001 - Redis unreachable
                renewed, error = 0, exc
            since = time.monotonic() - last_ok
            if renewed:
                last_ok, wait = time.monotonic(), HEARTBEAT_SECONDS
                continue
            # A failed call is not a lost lock: the lock is still ours until its
            # TTL runs out (real run, cycle 5: one blip discarded 44 min of work).
            # Retry until one heartbeat before it could expire, then fail closed.
            if error is not None and since < LOCK_TTL_MS / 1000 - HEARTBEAT_SECONDS:
                wait = min(1.0, HEARTBEAT_SECONDS)
                continue
            logger.warning("Job lock lost: %s %.1fs after the last renewal (video_id=%s)",
                           f"Redis unreachable ({error})" if error is not None
                           else "lock expired or taken over", since, self.video_id)
            self.lost.set()              # fail closed: never commit again
            return

    def valid(self) -> bool:
        """May this task commit right now? Epoch current, lock still ours."""
        if self.lost.is_set():
            return False
        try:
            return bool(int(client().eval(_VERIFY, 2, *_keys(self.video_id), str(self.epoch), self.owner)))
        except Exception:  # noqa: BLE001
            self.lost.set()
            return False

    def release(self, *, keep_lock: bool = False) -> None:
        """Stop the heartbeat and free the lock. ``keep_lock``: a Celery retry
        of this task (same task id, so the same owner) takes the lock over;
        otherwise it expires within the TTL."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if keep_lock:
            return
        try:
            client().eval(_RELEASE, 1, _keys(self.video_id)[1], self.owner)
        except Exception:  # noqa: BLE001 - expires on its own within the TTL
            pass


CURRENT: contextvars.ContextVar[Ownership | None] = contextvars.ContextVar("reeliq_ownership", default=None)
