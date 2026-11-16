"""
services/benchmark/models.py

Domain models for the Studio Horizon Benchmark Harness.

This is an INTERNAL ENGINEERING PLATFORM — not a user-facing feature.
It is used to continuously measure and improve the intelligence pipeline.
Designed for reproducibility, explainability, and future scalability.

Design:
  - BenchmarkConfig controls what runs, not how. Config is immutable once set.
  - BenchmarkDataset describes the input — files, URLs, or future datasets.
  - StageResult captures timing, metrics, artifacts, and errors for ONE stage.
  - BenchmarkMetric is an atomic measurement — name, value, unit, stage, tags.
  - BenchmarkArtifact is a reference to a persisted file — path, type, stage.
  - BenchmarkRun is the complete record of one execution.
  - BenchmarkReport is the structured output — JSON for machines, markdown for humans.
  - Separation: models define WHAT data exists; pipeline.py defines HOW it's produced.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DatasetSourceType(str, Enum):
    """Type of video source in a benchmark dataset."""
    VIDEO_FILE = "video_file"
    YOUTUBE_URL = "youtube_url"
    SYNTHETIC = "synthetic"
    PREVIOUSLY_DOWNLOADED = "previously_downloaded"


class BenchmarkDataset(BaseModel):
    """A single video entry in a benchmark dataset.

    Describes what to run the pipeline on. Each entry is one video.
    Datasets are versioned so benchmark runs are reproducible.
    """
    video_id: str
    source_type: DatasetSourceType = DatasetSourceType.VIDEO_FILE
    source_path: str = ""
    source_url: str = ""
    label: str = ""
    expected_duration_seconds: Optional[float] = None
    tags: list[str] = Field(default_factory=list)


class BenchmarkConfig(BaseModel):
    """Configuration for a single benchmark run.

    Controls which modules run, resource tracking, artifact persistence.
    Does NOT control per-module algorithms — those belong to module configs.
    """
    enabled: bool = True
    run_name: str = ""
    description: str = ""

    # Module toggles
    run_acquisition: bool = True
    run_content_routing: bool = True
    run_segment_intelligence: bool = True
    run_topic_intelligence: bool = True
    run_speaker_intelligence: bool = True
    run_scene_intelligence: bool = True
    run_emotion_intelligence: bool = True
    run_story_intelligence: bool = True
    run_candidate_generation: bool = True
    run_candidate_evaluation: bool = True
    run_candidate_ranking: bool = True
    run_portfolio_selection: bool = True
    run_boundary_refinement: bool = True

    # Resource tracking
    track_memory: bool = True
    track_layer_sizes: bool = True
    persist_artifacts: bool = True
    artifact_output_dir: str = ""

    # Execution
    sequential: bool = True
    timeout_seconds: float = Field(default=600.0, ge=0.0)

    # Metadata
    git_commit: str = ""
    engine_versions: dict[str, str] = Field(default_factory=dict)
    platform_info: dict[str, str] = Field(default_factory=dict)
    random_seed: int = Field(default=42, ge=0)


class BenchmarkMetric(BaseModel):
    """A single atomic measurement from one benchmark run.

    Every metric has a name, value, unit, and origin stage. Tags allow
    flexible filtering without schema changes.

    Design:
      - value is float — all metrics reduce to numbers for comparison.
      - stage identifies which pipeline stage produced it.
      - tags enable cross-cutting queries ("all latency metrics").
      - unit enables automatic formatting (ms, MB, count, ratio).
    """
    name: str
    value: float
    unit: str = ""
    stage: str = ""
    tags: list[str] = Field(default_factory=list)
    description: str = ""


class BenchmarkArtifact(BaseModel):
    """Reference to a persisted file produced during benchmarking.

    Artifacts are NEVER inlined in the report — they are file references.
    This keeps reports small and enables lazy loading of large data.
    """
    file_path: str
    artifact_type: str  # "transcript", "segment_layer", "candidate_generation", "report", etc.
    stage: str = ""
    description: str = ""
    file_size_bytes: Optional[int] = None
    mime_type: str = "application/json"


class StageResult(BaseModel):
    """Result of executing ONE pipeline stage.

    Captures timing, success/failure, metrics, artifacts, and errors
    for a single stage. Stages are independent — one failure does not
    prevent subsequent stages from running.

    Design:
      - elapsed_seconds is wall-clock time for the stage.
      - success=True means the stage completed without error.
      - skipped=True means the stage was configured off.
      - layer_size records the output layer cardinality (candidates, segments, etc.).
      - metrics are stage-specific measurements.
      - artifacts are references to persisted files.
    """
    stage_name: str
    success: bool = True
    skipped: bool = False
    elapsed_seconds: float = 0.0
    cpu_percent: Optional[float] = None
    memory_mb: Optional[float] = None
    layer_size: Optional[int] = None
    layer_type: str = ""
    metrics: list[BenchmarkMetric] = Field(default_factory=list)
    artifacts: list[BenchmarkArtifact] = Field(default_factory=list)
    error_message: str = ""
    error_traceback: str = ""
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None


class BenchmarkRun(BaseModel):
    """Complete record of one benchmark execution.

    This is the top-level output of a benchmark run. It includes config,
    dataset, all stage results, aggregated metrics, artifact catalog,
    and execution metadata.

    Design:
      - Every run is self-contained — config + results in one object.
      - stage_order lists the execution order of stages.
      - aggregate_metrics provides pipeline-wide summary metrics.
      - generated_at enables trend analysis across runs.
    """
    run_id: str
    benchmark_version: int = Field(default=1, ge=1)
    config: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    dataset_entry: BenchmarkDataset = Field(default_factory=lambda: BenchmarkDataset(video_id=""))
    stages: dict[str, StageResult] = Field(default_factory=dict)
    stage_order: list[str] = Field(default_factory=list)
    metrics: list[BenchmarkMetric] = Field(default_factory=list)
    artifacts: list[BenchmarkArtifact] = Field(default_factory=list)
    engine_versions: dict[str, str] = Field(default_factory=dict)
    schema_versions: dict[str, int] = Field(default_factory=dict)
    git_commit: str = ""
    platform_info: dict[str, str] = Field(default_factory=dict)
    total_elapsed_seconds: float = 0.0
    total_stages_run: int = 0
    total_stages_succeeded: int = 0
    total_stages_failed: int = 0
    total_stages_skipped: int = 0
    all_succeeded: bool = True
    error_summary: str = ""
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BenchmarkReport(BaseModel):
    """Structured benchmark report.

    Produced from a BenchmarkRun. Contains both machine-readable (JSON)
    and human-readable (markdown) representations.

    Design:
      - json_report is the complete machine-readable report.
      - markdown_report is the human-readable summary.
      - summary provides quick-glance stats.
      - trend_keys enable comparison across runs.
    """
    run_id: str
    benchmark_version: int = 1
    summary: str = ""
    json_report: str = ""
    markdown_report: str = ""
    trend_keys: dict[str, float] = Field(default_factory=dict)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class BenchmarkSuiteConfig(BaseModel):
    """Configuration for a benchmark SUITE (multiple runs).

    Defines which datasets to run against which configurations.
    For Sprint 1, this supports sequential batch runs.
    """
    name: str = "unnamed_suite"
    description: str = ""
    runs: list[BenchmarkConfig] = Field(default_factory=list)
    datasets: list[BenchmarkDataset] = Field(default_factory=list)
    output_dir: str = ".benchmark_results"
    sequential: bool = True
    stop_on_first_failure: bool = False
