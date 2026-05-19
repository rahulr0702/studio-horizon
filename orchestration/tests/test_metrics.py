"""
Tests for telemetry metrics collection.
"""

from __future__ import annotations

from orchestration.telemetry.metrics import (
    PipelineMetrics,
    TaskMetricsCollector,
    default_task_metrics,
    increment_task_counter,
    record_task_duration,
    record_queue_latency,
)
from orchestration.telemetry.instrumentation import instrument_task, task_timed


class TestPipelineMetrics:
    """Verify PipelineMetrics calculations."""

    def test_defaults(self):
        m = PipelineMetrics()
        assert m.total_runs == 0
        assert m.avg_duration_ms == 0.0
        assert m.success_rate == 1.0

    def test_avg_duration(self):
        m = PipelineMetrics(total_runs=2, total_duration_ms=100.0)
        assert m.avg_duration_ms == 50.0

    def test_success_rate(self):
        m = PipelineMetrics(total_runs=4, total_success=3)
        assert m.success_rate == 0.75

    def test_to_dict(self):
        m = PipelineMetrics(total_runs=1, total_success=1, total_duration_ms=500.0)
        d = m.to_dict()
        assert d["total_runs"] == 1
        assert d["success_rate"] == 1.0


class TestTaskMetricsCollector:
    """Verify metrics collection and retrieval."""

    def test_record_run(self):
        collector = TaskMetricsCollector()
        collector.record_run("test_task", success=True, duration_ms=100.0)
        m = collector.get_metrics("test_task")
        assert m is not None
        assert m.total_runs == 1
        assert m.total_success == 1
        assert m.total_duration_ms == 100.0

    def test_record_failure(self):
        collector = TaskMetricsCollector()
        collector.record_run("fail_task", success=False, duration_ms=50.0)
        m = collector.get_metrics("fail_task")
        assert m.total_failures == 1
        assert m.success_rate == 0.0

    def test_record_multiple(self):
        collector = TaskMetricsCollector()
        for i in range(10):
            collector.record_run("batch", success=i % 2 == 0, duration_ms=float(i * 10))
        m = collector.get_metrics("batch")
        assert m.total_runs == 10
        assert m.total_success == 5
        assert m.total_failures == 5

    def test_all_metrics(self):
        collector = TaskMetricsCollector()
        collector.record_run("a", success=True, duration_ms=1.0)
        collector.record_run("b", success=False, duration_ms=2.0)
        all_m = collector.all_metrics()
        assert "a" in all_m
        assert "b" in all_m

    def test_reset_single(self):
        collector = TaskMetricsCollector()
        collector.record_run("keep", success=True, duration_ms=1.0)
        collector.record_run("clear", success=True, duration_ms=1.0)
        collector.reset("clear")
        assert collector.get_metrics("clear") is None
        assert collector.get_metrics("keep") is not None

    def test_reset_all(self):
        collector = TaskMetricsCollector()
        collector.record_run("a", success=True, duration_ms=1.0)
        collector.record_run("b", success=True, duration_ms=1.0)
        collector.reset()
        assert len(collector.all_metrics()) == 0

    def test_convenience_functions(self):
        increment_task_counter("conv", success=True)
        record_task_duration("conv", 100.0, success=True)
        record_queue_latency("conv", 50.0)
        m = default_task_metrics.get_metrics("conv")
        assert m is not None
        assert m.total_runs >= 3


class TestInstrumentation:
    """Verify task instrumentation decorator/context manager."""

    def test_instrument_success(self):
        collector = TaskMetricsCollector()

        @instrument_task("decorated_test")
        def my_func():
            return {"success": True}

        # We can't easily check the decorator's internal collector,
        # but it should not raise
        result = my_func()
        assert result == {"success": True}

    def test_task_timed_context(self):
        with task_timed("timed_block") as timing:
            pass
        assert "duration_ms" in timing
        assert timing["duration_ms"] >= 0.0
