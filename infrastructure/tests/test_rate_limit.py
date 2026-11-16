"""Unit tests for infrastructure.auth.rate_limit."""

from __future__ import annotations

import asyncio
import threading

import pytest

from infrastructure.auth.rate_limit import HashingGate, HashingSaturated, SlidingWindowLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_sliding_window_blocks_then_recovers():
    clock = Clock()
    limiter = SlidingWindowLimiter(3, 60, clock=clock)
    for _ in range(3):
        assert limiter.retry_after("k") == 0
        limiter.hit("k")
    assert limiter.retry_after("k") == 60
    clock.now += 30
    assert limiter.retry_after("k") == 30
    clock.now += 30.01
    assert limiter.retry_after("k") == 0


def test_keys_are_independent_and_reset_works():
    limiter = SlidingWindowLimiter(1, 60, clock=Clock())
    limiter.hit("a")
    assert limiter.retry_after("a") > 0 and limiter.retry_after("b") == 0
    limiter.reset("a")
    assert limiter.retry_after("a") == 0


def test_memory_is_bounded():
    limiter = SlidingWindowLimiter(1, 60, max_keys=100, clock=Clock())
    for i in range(10_000):
        limiter.hit(f"k{i}")
    assert len(limiter._events) <= 100


def test_thread_safety():
    limiter = SlidingWindowLimiter(10_000, 60)
    threads = [threading.Thread(target=lambda: [limiter.hit("k") for _ in range(500)])
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(limiter._events["k"]) == 4000


def test_invalid_limiter_config():
    with pytest.raises(ValueError):
        SlidingWindowLimiter(0, 60)
    with pytest.raises(ValueError):
        HashingGate(0, 0)


def test_gate_capacity_and_refusal():
    gate = HashingGate(2, 1)
    assert [gate.try_acquire() for _ in range(4)] == [True, True, True, False]
    gate.release()
    assert gate.try_acquire()


def test_run_with_slot_raises_when_full_and_releases_after_use():
    gate = HashingGate(1, 0)

    async def go():
        name = await gate.run_with_slot(lambda: threading.current_thread().name)
        assert name.startswith("reeliq-hash")
        assert gate.try_acquire()  # slot was released
        with pytest.raises(HashingSaturated):
            await gate.run_with_slot(lambda: None)
        gate.release()

    asyncio.run(go())


def test_slot_released_even_when_work_fails():
    gate = HashingGate(1, 0)

    async def go():
        with pytest.raises(ZeroDivisionError):
            await gate.run_with_slot(lambda: 1 / 0)
        assert gate.try_acquire()

    asyncio.run(go())
