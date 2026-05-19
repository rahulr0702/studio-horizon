"""
Tests for queue definitions and routing helpers.
"""

from __future__ import annotations

import pytest

from orchestration.queue.queues import (
    QueueName,
    get_queue_for_stage,
    get_gpu_queue_for_stage,
    task_routes,
)


class TestQueueName:
    """Verify the QueueName enum values."""

    def test_acquisition_queue(self):
        assert "acquisition" in QueueName.ACQUISITION.value

    def test_transcription_queue(self):
        assert "transcription" in QueueName.TRANSCRIPTION.value

    def test_gpu_transcription_queue(self):
        assert "gpu" in QueueName.GPU_TRANSCRIPTION.value
        assert "transcription" in QueueName.GPU_TRANSCRIPTION.value

    def test_default_queue(self):
        assert "default" in QueueName.DEFAULT.value


class TestGetQueueForStage:
    """Verify stage-to-queue mapping."""

    def test_known_stages(self):
        assert get_queue_for_stage("acquisition") is not None
        assert get_queue_for_stage("transcription") is not None
        assert get_queue_for_stage("rendering") is not None
        assert get_queue_for_stage("export") is not None

    def test_unknown_stage_raises(self):
        with pytest.raises(ValueError, match="Unknown pipeline stage"):
            get_queue_for_stage("nonexistent")


class TestGetGPUQueue:
    """Verify GPU queue resolution."""

    def test_gpu_stages_have_queues(self):
        assert get_gpu_queue_for_stage("transcription") is not None
        assert get_gpu_queue_for_stage("rendering") is not None

    def test_non_gpu_stage_returns_none(self):
        assert get_gpu_queue_for_stage("acquisition") is None
        assert get_gpu_queue_for_stage("export") is None


class TestTaskRoutes:
    """Verify task routing table."""

    def test_routes_contain_all_stages(self):
        routes = task_routes()
        assert "orchestration.tasks.acquisition.*" in routes
        assert "orchestration.tasks.normalization.*" in routes
        assert "orchestration.tasks.clip_detection.*" in routes
        assert "orchestration.tasks.export.*" in routes
