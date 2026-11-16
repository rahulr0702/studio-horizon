"""
tests for services/benchmark/models.py

Covers:
  - Model validation and defaults
  - DatasetSourceType enum
  - BenchmarkConfig construction
  - BenchmarkMetric creation
  - BenchmarkArtifact references
  - StageResult states (success, failure, skipped)
  - BenchmarkRun aggregation
  - BenchmarkReport structure
  - BenchmarkSuiteConfig
  - Serialization round-trip
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from services.benchmark.models import (
    BenchmarkArtifact,
    BenchmarkConfig,
    BenchmarkDataset,
    BenchmarkMetric,
    BenchmarkReport,
    BenchmarkRun,
    BenchmarkSuiteConfig,
    DatasetSourceType,
    StageResult,
)


class TestDatasetSourceType:

    def test_values(self):
        assert DatasetSourceType.VIDEO_FILE.value == "video_file"
        assert DatasetSourceType.YOUTUBE_URL.value == "youtube_url"
        assert DatasetSourceType.SYNTHETIC.value == "synthetic"
        assert DatasetSourceType.PREVIOUSLY_DOWNLOADED.value == "previously_downloaded"


class TestBenchmarkDataset:

    def test_minimal(self):
        ds = BenchmarkDataset(video_id="v1")
        assert ds.video_id == "v1"
        assert ds.source_type == DatasetSourceType.VIDEO_FILE
        assert ds.tags == []

    def test_full_construction(self):
        ds = BenchmarkDataset(
            video_id="v1",
            source_type=DatasetSourceType.YOUTUBE_URL,
            source_url="https://youtube.com/watch?v=test",
            label="Test video",
            expected_duration_seconds=120.0,
            tags=["test", "short"],
        )
        assert ds.source_url == "https://youtube.com/watch?v=test"
        assert ds.expected_duration_seconds == 120.0

    def test_serialization_round_trip(self):
        ds = BenchmarkDataset(
            video_id="v1",
            source_type=DatasetSourceType.SYNTHETIC,
            label="Round trip",
        )
        data = ds.model_dump(mode="json")
        restored = BenchmarkDataset.model_validate(data)
        assert restored.video_id == "v1"
        assert restored.source_type == DatasetSourceType.SYNTHETIC


class TestBenchmarkConfig:

    def test_defaults(self):
        config = BenchmarkConfig()
        assert config.enabled is True
        assert config.run_acquisition is True
        assert config.run_boundary_refinement is True
        assert config.track_memory is True
        assert config.track_layer_sizes is True
        assert config.random_seed == 42

    def test_custom(self):
        config = BenchmarkConfig(
            run_name="test_run",
            run_acquisition=False,
            run_candidate_ranking=False,
            track_memory=False,
            timeout_seconds=300.0,
        )
        assert config.run_name == "test_run"
        assert config.run_acquisition is False
        assert config.run_candidate_ranking is False
        assert config.timeout_seconds == 300.0

    def test_versions_dict(self):
        config = BenchmarkConfig(
            engine_versions={"story": "1.0", "cg": "1.0"},
            platform_info={"os": "linux", "python": "3.11"},
        )
        assert config.engine_versions["story"] == "1.0"
        assert config.platform_info["os"] == "linux"


class TestBenchmarkMetric:

    def test_minimal(self):
        m = BenchmarkMetric(name="latency", value=1.5)
        assert m.name == "latency"
        assert m.value == 1.5
        assert m.unit == ""
        assert m.stage == ""
        assert m.tags == []

    def test_full(self):
        m = BenchmarkMetric(
            name="cg.latency_seconds",
            value=0.25,
            unit="s",
            stage="candidate_generation",
            tags=["latency", "candidate_generation"],
            description="Candidate generation wall-clock time",
        )
        assert m.unit == "s"
        assert "latency" in m.tags


class TestBenchmarkArtifact:

    def test_minimal(self):
        a = BenchmarkArtifact(file_path="/tmp/test.json", artifact_type="transcript")
        assert a.stage == ""
        assert a.file_size_bytes is None

    def test_full(self):
        a = BenchmarkArtifact(
            file_path="/tmp/test.json",
            artifact_type="segment_layer",
            stage="segment_intelligence",
            description="Segment layer output",
            file_size_bytes=1024,
            mime_type="application/json",
        )
        assert a.file_size_bytes == 1024


class TestStageResult:

    def test_default(self):
        sr = StageResult(stage_name="test")
        assert sr.success is True
        assert sr.skipped is False
        assert sr.elapsed_seconds == 0.0
        assert sr.metrics == []
        assert sr.artifacts == []

    def test_success(self):
        sr = StageResult(
            stage_name="test",
            success=True,
            elapsed_seconds=1.5,
            layer_size=42,
            metrics=[BenchmarkMetric(name="m1", value=1.0)],
        )
        assert sr.elapsed_seconds == 1.5
        assert sr.layer_size == 42

    def test_skipped(self):
        sr = StageResult(stage_name="test", skipped=True)
        assert sr.skipped is True

    def test_failure(self):
        sr = StageResult(
            stage_name="test",
            success=False,
            error_message="Something broke",
            error_traceback="Traceback...",
        )
        assert sr.success is False
        assert "Something broke" in sr.error_message

    def test_timestamps_auto(self):
        sr = StageResult(stage_name="test")
        assert sr.started_at is not None
        assert isinstance(sr.started_at, datetime)
        assert sr.started_at.tzinfo is not None

    def test_serialization(self):
        sr = StageResult(
            stage_name="test",
            success=True,
            elapsed_seconds=0.5,
            layer_size=10,
        )
        data = sr.model_dump(mode="json")
        restored = StageResult.model_validate(data)
        assert restored.stage_name == "test"
        assert restored.elapsed_seconds == 0.5
        assert restored.layer_size == 10


class TestBenchmarkRun:

    def test_minimal(self):
        run = BenchmarkRun(run_id="test_001")
        assert run.run_id == "test_001"
        assert run.benchmark_version == 1
        assert run.stages == {}
        assert run.metrics == []
        assert run.all_succeeded is True

    def test_with_stages(self):
        sr = StageResult(stage_name="test_stage", success=True, elapsed_seconds=1.0)
        run = BenchmarkRun(
            run_id="test_001",
            stages={"test_stage": sr},
            stage_order=["test_stage"],
            total_stages_run=1,
            total_stages_succeeded=1,
            all_succeeded=True,
            total_elapsed_seconds=1.0,
        )
        assert run.stages["test_stage"].elapsed_seconds == 1.0
        assert run.all_succeeded is True

    def test_with_failure(self):
        sr = StageResult(
            stage_name="failed_stage",
            success=False,
            error_message="Error",
        )
        run = BenchmarkRun(
            run_id="test_002",
            stages={"failed_stage": sr},
            stage_order=["failed_stage"],
            total_stages_run=1,
            total_stages_failed=1,
            all_succeeded=False,
            error_summary="[failed_stage] Error",
        )
        assert run.all_succeeded is False
        assert run.error_summary != ""

    def test_with_metrics(self):
        metrics = [BenchmarkMetric(name="m1", value=1.0, stage="test")]
        artifacts = [BenchmarkArtifact(file_path="/tmp/x.json", artifact_type="test")]
        run = BenchmarkRun(
            run_id="test_003",
            metrics=metrics,
            artifacts=artifacts,
            total_stages_run=1,
            total_stages_succeeded=1,
        )
        assert len(run.metrics) == 1
        assert len(run.artifacts) == 1

    def test_generated_at_auto(self):
        run = BenchmarkRun(run_id="test_004")
        assert run.generated_at is not None
        assert run.generated_at.tzinfo is not None

    def test_versions(self):
        run = BenchmarkRun(
            run_id="test_005",
            engine_versions={"story": "1.0"},
            schema_versions={"story": 1},
            git_commit="abc123",
        )
        assert run.engine_versions["story"] == "1.0"
        assert run.schema_versions["story"] == 1
        assert run.git_commit == "abc123"


class TestBenchmarkReport:

    def test_minimal(self):
        report = BenchmarkReport(run_id="test_001")
        assert report.run_id == "test_001"
        assert report.summary == ""
        assert report.json_report == ""
        assert report.markdown_report == ""
        assert report.trend_keys == {}

    def test_with_data(self):
        report = BenchmarkReport(
            run_id="test_001",
            summary="Pipeline completed",
            json_report='{"status": "ok"}',
            markdown_report="# Report",
            trend_keys={"total_time": 1.5},
        )
        assert report.summary == "Pipeline completed"
        assert report.trend_keys["total_time"] == 1.5


class TestBenchmarkSuiteConfig:

    def test_default(self):
        suite = BenchmarkSuiteConfig()
        assert suite.name == "unnamed_suite"
        assert suite.runs == []
        assert suite.datasets == []
        assert suite.output_dir == ".benchmark_results"
        assert suite.sequential is True
        assert suite.stop_on_first_failure is False

    def test_with_data(self):
        config = BenchmarkConfig(run_name="run1")
        dataset = BenchmarkDataset(video_id="v1")
        suite = BenchmarkSuiteConfig(
            name="test_suite",
            runs=[config],
            datasets=[dataset],
            stop_on_first_failure=True,
        )
        assert len(suite.runs) == 1
        assert len(suite.datasets) == 1
        assert suite.stop_on_first_failure is True
