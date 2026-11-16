"""In-process throttling for authentication endpoints.

``SlidingWindowLimiter`` counts events per key in a rolling window and is
checked *before* any password hashing, so floods are rejected for the cost of
a dict lookup. Memory is bounded: at most ``max_keys`` keys are tracked, and
the least recently used key is evicted first.

Scope: per process. With several API processes, each process enforces the
limit independently; the database-backed account lockout is the shared,
cross-process control.

``HashingGate`` bounds concurrent password-hash work (in flight plus a short
queue). Callers that cannot get a slot are told to back off (HTTP 503)
instead of queueing without limit.
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

T = TypeVar("T")


class SlidingWindowLimiter:
    def __init__(
        self,
        limit: int,
        window_seconds: float,
        *,
        max_keys: int = 100_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1 or window_seconds <= 0:
            raise ValueError("limit and window must be positive")
        self.limit = limit
        self.window = float(window_seconds)
        self._max_keys = max_keys
        self._clock = clock
        self._events: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def _prune(self, key: str, now: float) -> deque[float]:
        events = self._events.get(key)
        if events is None:
            events = deque()
            self._events[key] = events
            while len(self._events) > self._max_keys:
                self._events.popitem(last=False)
        else:
            self._events.move_to_end(key)
        cutoff = now - self.window
        while events and events[0] <= cutoff:
            events.popleft()
        return events

    def retry_after(self, key: str) -> int:
        """0 when allowed; otherwise whole seconds until a slot frees up."""
        with self._lock:
            now = self._clock()
            events = self._prune(key, now)
            if len(events) < self.limit:
                return 0
            return max(1, math.ceil(events[0] + self.window - now))

    def hit(self, key: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune(key, now).append(now)

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


class HashingSaturated(RuntimeError):
    """No hashing capacity is available right now (maps to HTTP 503)."""


class HashingGate:
    """Bounded executor for CPU/memory-heavy password hashing.

    ``workers`` jobs run at once in dedicated threads (never on the event
    loop); up to ``queue`` more may wait. Anything beyond that is refused
    immediately with ``HashingSaturated``.
    """

    def __init__(self, workers: int, queue: int) -> None:
        if workers < 1 or queue < 0:
            raise ValueError("workers must be >= 1 and queue >= 0")
        self.capacity = workers + queue
        self._slots = threading.BoundedSemaphore(self.capacity)
        self._executor = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="reeliq-hash"
        )

    def try_acquire(self) -> bool:
        return self._slots.acquire(blocking=False)

    def release(self) -> None:
        self._slots.release()

    async def run(self, fn: Callable[..., T], *args) -> T:
        """Run ``fn`` on the hashing pool; the caller must hold a slot."""
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    async def run_with_slot(self, fn: Callable[..., T], *args) -> T:
        """Acquire a slot (or raise ``HashingSaturated``), run, release."""
        if not self.try_acquire():
            raise HashingSaturated("Password service is busy")
        try:
            return await self.run(fn, *args)
        finally:
            self.release()
