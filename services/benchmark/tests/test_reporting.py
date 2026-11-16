"""
tests for services/benchmark/reporting.py

Covers:
  - Report generation from BenchmarkRun
  - JSON report structure and content
  - Markdown report structure and content
  - Summary string generation
  - Trend keys extraction
  - Empty/failed run handling
  - Round-trip JSON validation
"""

from __future__ import annotations

import json

import pytest

from services.benchmark.models import (
    BenchmarkArtifact,
    BenchmarkConfig,
    BenchmarkDataset,
    BenchmarkMetric,
    BenchmarkReport,
    BenchmarkRun,
    StageResult,
)
from services.benchmark.reporting import (
    generate_report,
    generate_json_report,
    generate_markdown_report,
    _build_trend_keys,
    _build_summary,
)


def _make_successful_run() -> BenchmarkRun:
    """Create a minimal successful benchmark run."""
    sr = StageResult(
        stage_name="test_stage",
        success=True,
        elapsed_seconds=1.5,
        layer_size=10,
        memory_mb=100.0,
        metrics=[
            BenchmarkMetric(name="test.latency", value=1.5, unit="s", stage="test_stage", tags=["latency"]),
        ],
        artifacts=[
            BenchmarkArtifact(
                file_path="/tmp/test.json",
                artifact_type="test_layer",
                stage="test_stage",
                file_size_bytes=512,
            ),
        ],
    )
    return BenchmarkRun(
        run_id="test_run_001",
        stages={"test_stage": sr},
        stage_order=["test_stage"],
        metrics=[
            BenchmarkMetric(name="test.latency", value=1.5, unit="s", stage="test_stage", tags=["latency"]),
            BenchmarkMetric(name="pipeline.total_latency_seconds", value=1.5, unit="s", stage="pipeline", tags=["latency", "pipeline"]),
        ],
        artifacts=[BenchmarkArtifact(file_path="/tmp/test.json", artifact_type="test_layer", stage="test_stage")],
        engine_versions={"test": "1.0"},
        schema_versions={"test": 1},
        total_elapsed_seconds=1.5,
        total_stages_run=1,
        total_stages_succeeded=1,
        all_succeeded=True,
    )


def _make_failed_run() -> BenchmarkRun:
    """Create a minimal failed benchmark run."""
    sr = StageResult(
        stage_name="failed_stage",
        success=False,
        elapsed_seconds=0.5,
        error_message="ValueError: something broke",
        error_traceback="Traceback (most recent call last):\n  ...",
    )
    return BenchmarkRun(
        run_id="test_run_002",
        stages={"failed_stage": sr},
        stage_order=["failed_stage"],
        total_elapsed_seconds=0.5,
        total_stages_run=1,
        total_stages_failed=1,
        all_succeeded=False,
        error_summary="[failed_stage] ValueError: something broke",
    )


class TestGenerateReport:

    def test_generate_from_successful_run(self):
        run = _make_successful_run()
        report = generate_report(run)
        assert isinstance(report, BenchmarkReport)
        assert report.run_id == "test_run_001"
        assert report.json_report != ""
        assert report.markdown_report != ""
        assert report.summary != ""
        assert len(report.trend_keys) > 0

    def test_generate_from_failed_run(self):
        run = _make_failed_run()
        report = generate_report(run)
        assert report.run_id == "test_run_002"
        assert "Error" in report.summary or "FAILED" in report.summary.upper() or "Failed" in report.summary


class TestJsonReport:

    def test_json_report_is_valid(self):
        run = _make_successful_run()
        json_str = generate_json_report(run)
        data = json.loads(json_str)
        assert data["meta"]["run_id"] == "test_run_001"
        assert data["meta"]["report_type"] == "studio_horizon_benchmark"
        assert data["summary"]["all_succeeded"] is True
        assert data["summary"]["total_elapsed_seconds"] == 1.5

    def test_json_report_has_stages(self):
        run = _make_successful_run()
        json_str = generate_json_report(run)
        data = json.loads(json_str)
        assert "test_stage" in data["stages"]
        assert data["stages"]["test_stage"]["success"] is True

    def test_json_report_has_metrics(self):
        run = _make_successful_run()
        json_str = generate_json_report(run)
        data = json.loads(json_str)
        assert len(data["metrics"]) >= 1

    def test_json_report_has_artifacts(self):
        run = _make_successful_run()
        json_str = generate_json_report(run)
        data = json.loads(json_str)
        assert len(data["artifacts"]) >= 1

    def test_json_report_failed_run(self):
        run = _make_failed_run()
        json_str = generate_json_report(run)
        data = json.loads(json_str)
        assert data["summary"]["all_succeeded"] is False
        assert "error_summary" in data["summary"]


class TestMarkdownReport:

    def test_markdown_report_structure(self):
        run = _make_successful_run()
        md = generate_markdown_report(run)
        assert "# Studio Horizon Benchmark Report" in md
        assert "## Summary" in md
        assert "## Stage Results" in md
        assert "✅ Pass" in md or "Pass" in md

    def test_markdown_report_failed_run(self):
        run = _make_failed_run()
        md = generate_markdown_report(run)
        assert "## Failure Details" in md
        assert "## Stage Results" in md
        assert "ValueError" in md

    def test_markdown_has_engine_versions(self):
        run = _make_successful_run()
        md = generate_markdown_report(run)
        assert "## Engine Versions" in md
        assert "| test | 1.0 |" in md

    def test_markdown_has_latency_breakdown(self):
        run = _make_successful_run()
        md = generate_markdown_report(run)
        assert "## Stage Latency Breakdown" in md


class TestSummary:

    def test_all_passed_summary(self):
        run = _make_successful_run()
        summary = _build_summary(run)
        assert "ALL PASSED" in summary
        assert "test_run_001" in summary

    def test_failed_summary(self):
        run = _make_failed_run()
        summary = _build_summary(run)
        assert "FAILED" in summary or "failed" in summary


class TestTrendKeys:

    def test_build_trend_keys(self):
        run = _make_successful_run()
        keys = _build_trend_keys(run)
        assert "total_elapsed_seconds" in keys
        assert keys["total_elapsed_seconds"] == 1.5
        assert "latency.test_stage" in keys
        assert keys["latency.test_stage"] == 1.5

    def test_trend_keys_layer_size(self):
        run = _make_successful_run()
        keys = _build_trend_keys(run)
        assert "layer_size.test_stage" in keys
        assert keys["layer_size.test_stage"] == 10.0

    def test_trend_keys_schema(self):
        run = _make_successful_run()
        keys = _build_trend_keys(run)
        assert "schema.test" in keys
        assert keys["schema.test"] == 1.0

    def test_trend_keys_empty_run(self):
        run = BenchmarkRun(run_id="empty")
        keys = _build_trend_keys(run)
        assert "total_elapsed_seconds" in keys
        assert keys["total_elapsed_seconds"] == 0.0


class TestReportRoundTrip:

    def test_report_contains_trend_keys(self):
        run = _make_successful_run()
        report = generate_report(run)
        assert len(report.trend_keys) > 0
        assert report.trend_keys["total_elapsed_seconds"] == 1.5
