"""
Tests for the base task class and task lifecycle helpers.
"""

from __future__ import annotations

from orchestration.tasks.base import HorizonTask, transition_job_to_processing, complete_job_stage


class TestHorizonTask:
    """Verify HorizonTask base class configuration."""

    def test_task_attributes(self):
        assert HorizonTask.autoretry_for == (Exception,)
        assert HorizonTask.max_retries >= 0
        assert HorizonTask.retry_backoff > 0.0
        assert HorizonTask.retry_jitter is True

    def test_extract_video_id_from_kwargs(self):
        task = HorizonTask()
        # Simulate the _extract_video_id call using the method directly
        # (need to set request context, which requires a Celery app)
        vid = task._extract_video_id((), {"video_id": "test123"})
        assert vid == "test123"

    def test_extract_video_id_from_args(self):
        task = HorizonTask()
        vid = task._extract_video_id(("test456",), {})
        assert vid == "test456"

    def test_extract_video_id_unknown(self):
        task = HorizonTask()
        vid = task._extract_video_id((), {})
        assert vid == "unknown"
