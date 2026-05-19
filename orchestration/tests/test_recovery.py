"""
Tests for failure recovery and idempotency utilities.
"""

from __future__ import annotations

import pytest

from orchestration.recovery.retry import (
    RetryPolicy,
    RetryState,
    exponential_backoff,
    should_retry,
    default_retry_policy,
)
from orchestration.recovery.idempotency import IdempotencyChecker
from orchestration.recovery.artifact_reuse import ArtifactReuseManager


class TestRetryPolicy:
    """Verify retry policy configuration."""

    def test_default_policy(self):
        policy = RetryPolicy()
        assert policy.max_retries == 3
        assert policy.base_delay_seconds == 10.0
        assert policy.jitter is True

    def test_exponential_backoff_increases(self):
        policy = RetryPolicy(base_delay_seconds=1.0, backoff_factor=2.0, jitter=False)
        d1 = exponential_backoff(policy, 1)
        d2 = exponential_backoff(policy, 2)
        d3 = exponential_backoff(policy, 3)
        assert d2 >= d1
        assert d3 >= d2

    def test_exponential_backoff_caps_at_max(self):
        policy = RetryPolicy(
            base_delay_seconds=10.0,
            backoff_factor=10.0,
            max_delay_seconds=30.0,
            jitter=False,
        )
        delay = exponential_backoff(policy, 5)
        assert delay <= 30.0

    def test_jitter_produces_variation(self):
        policy = RetryPolicy(base_delay_seconds=10.0, jitter=True)
        delays = [exponential_backoff(policy, 1) for _ in range(100)]
        # With jitter, we should see variation
        assert len(set(round(d, 1) for d in delays)) > 1

    def test_no_jitter_is_deterministic(self):
        policy = RetryPolicy(base_delay_seconds=5.0, jitter=False)
        delays = [exponential_backoff(policy, 2) for _ in range(10)]
        assert all(d == delays[0] for d in delays)


class TestShouldRetry:
    """Verify retry decision logic."""

    def test_should_retry_when_not_exhausted(self):
        state = RetryState(task_name="test", video_id="abc", attempt=1, max_retries=3)
        assert should_retry(ValueError("test"), default_retry_policy, state) is True

    def test_should_not_retry_when_exhausted(self):
        state = RetryState(task_name="test", video_id="abc", attempt=3, max_retries=3)
        assert should_retry(ValueError("test"), default_retry_policy, state) is False

    def test_retryable_exceptions_filter(self):
        policy = RetryPolicy(retryable_exceptions=(ValueError,))
        state = RetryState(task_name="test", video_id="abc", attempt=1, max_retries=3)
        assert should_retry(ValueError("ok"), policy, state) is True
        assert should_retry(RuntimeError("nope"), policy, state) is False


class TestRetryState:
    """Verify retry state tracking."""

    def test_initial_state(self):
        state = RetryState(task_name="test", video_id="abc")
        assert state.attempt == 0
        assert state.is_exhausted is False

    def test_record_attempt(self):
        state = RetryState(task_name="test", video_id="abc", max_retries=2)
        state.record_attempt()
        assert state.attempt == 1
        assert state.is_exhausted is False

    def test_record_with_error(self):
        state = RetryState(task_name="test", video_id="abc")
        state.record_attempt("Something broke")
        assert len(state.errors) == 1
        assert state.last_error == "Something broke"

    def test_is_exhausted(self):
        state = RetryState(task_name="test", video_id="abc", max_retries=1)
        state.record_attempt()
        state.record_attempt()
        assert state.is_exhausted is True


class TestIdempotencyChecker:
    """Verify idempotency key management (memory-only)."""

    def test_not_processed_initially(self):
        checker = IdempotencyChecker()
        assert checker.is_already_processed("transcription", "abc123") is False

    def test_mark_and_check(self):
        checker = IdempotencyChecker()
        checker.mark_processed("transcription", "abc123")
        assert checker.is_already_processed("transcription", "abc123") is True

    def test_different_stages_independent(self):
        checker = IdempotencyChecker()
        checker.mark_processed("acquisition", "abc123")
        assert checker.is_already_processed("acquisition", "abc123") is True
        assert checker.is_already_processed("transcription", "abc123") is False

    def test_different_videos_independent(self):
        checker = IdempotencyChecker()
        checker.mark_processed("transcription", "vid1")
        assert checker.is_already_processed("transcription", "vid1") is True
        assert checker.is_already_processed("transcription", "vid2") is False

    def test_clear_single(self):
        checker = IdempotencyChecker()
        checker.mark_processed("a", "v1")
        checker.mark_processed("b", "v1")
        checker.clear(stage="a")
        assert checker.is_already_processed("a", "v1") is False
        assert checker.is_already_processed("b", "v1") is True

    def test_clear_all(self):
        checker = IdempotencyChecker()
        checker.mark_processed("a", "v1")
        checker.mark_processed("b", "v1")
        checker.clear()
        assert checker.is_already_processed("a", "v1") is False
        assert checker.is_already_processed("b", "v1") is False
