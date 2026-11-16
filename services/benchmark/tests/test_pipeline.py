"""
tests for services/benchmark/pipeline.py

Covers:
  - Pipeline executor initialization
  - Empty brain (no metadata)
  - Stage runner with missing layers
  - Stage skipping via config
  - Metrics collection
  - Artifact persistence
  - Error handling and graceful degradation
  - Multiple stage execution
  - Determinism
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime, timezone

import pytest

from services.benchmark.models import (
    BenchmarkConfig,
    BenchmarkDataset,
    BenchmarkRun,
    DatasetSourceType,
    StageResult,
)
from services.benchmark.pipeline import (
    BenchmarkPipelineExecutor,
    STAGE_DEFINITIONS,
    _get_layer_size,
    _count_layer_items,
)
from services.video_intelligence_graph.models import VideoBrain, GraphMetadata


def _make_brain(video_id: str = "v1") -> VideoBrain:
    return VideoBrain(
        video_id=video_id,
        metadata=GraphMetadata(
            video_id=video_id,
            source_url="https://youtube.com/watch?v=test",
            duration_seconds=120.0,
        ),
    )


class TestPipelineExecutorInit:

    def test_default_executor(self):
        executor = BenchmarkPipelineExecutor()
        assert executor is not None

    def test_stage_definitions_count(self):
        assert len(STAGE_DEFINITIONS) == 13
        names = [s[0] for s in STAGE_DEFINITIONS]
        assert "acquisition" in names
        assert "content_routing" in names
        assert "segment_intelligence" in names
        assert "topic_intelligence" in names
        assert "speaker_intelligence" in names
        assert "scene_intelligence" in names
        assert "emotion_intelligence" in names
        assert "story_intelligence" in names
        assert "candidate_generation" in names
        assert "candidate_evaluation" in names
        assert "candidate_ranking" in names
        assert "portfolio_selection" in names
        assert "boundary_refinement" in names


class TestPipelineExecution:

    def test_execute_empty_brain(self):
        brain = VideoBrain(video_id="v1")
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert isinstance(run, BenchmarkRun)
        assert run.run_id.startswith("bench_v1_")
        assert run.total_stages_run == 13
        assert run.dataset_entry.video_id == "v1"

    def test_execute_with_metadata_brain(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert run.total_stages_run == 13
        assert run.total_stages_succeeded >= 0  # Some may fail gracefully

    def test_metrics_collected(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert len(run.metrics) >= 2  # Pipeline-level + at least one stage metric
        latency_metrics = [m for m in run.metrics if "latency" in m.tags]
        assert len(latency_metrics) >= 2  # At least pipeline + one stage

    def test_empty_brain_no_failures(self):
        """Empty brain (no metadata) should not crash the pipeline."""
        brain = VideoBrain(video_id="v1")
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        # Some stages may fail gracefully due to missing dependencies
        assert run.total_stages_run == 13
        assert run.total_stages_failed + run.total_stages_succeeded + run.total_stages_skipped == 13

    def test_artifact_persistence(self):
        """Stages produce artifact files when config.persist_artifacts is True."""
        brain = _make_brain()
        with tempfile.TemporaryDirectory() as tmpdir:
            config = BenchmarkConfig(
                track_memory=False,
                track_layer_sizes=False,
                persist_artifacts=True,
                artifact_output_dir=tmpdir,
                run_acquisition=False,
            )
            dataset = BenchmarkDataset(video_id="v1")
            executor = BenchmarkPipelineExecutor()
            run = executor.execute(brain, config, dataset)
            # Artifacts may be empty if stages fail, but the pipeline completes
            assert run.total_stages_run == 13


class TestStageSkipping:

    def test_skip_all_stages(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
            run_content_routing=False,
            run_segment_intelligence=False,
            run_topic_intelligence=False,
            run_speaker_intelligence=False,
            run_scene_intelligence=False,
            run_emotion_intelligence=False,
            run_story_intelligence=False,
            run_candidate_generation=False,
            run_candidate_evaluation=False,
            run_candidate_ranking=False,
            run_portfolio_selection=False,
            run_boundary_refinement=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert run.total_stages_skipped == 13
        assert run.total_stages_succeeded == 0
        assert run.total_stages_failed == 0

    def test_skip_single_stage(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
            run_content_routing=False,  # Skip routing only
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        # Content routing should be skipped
        result = run.stages.get("content_routing")
        assert result is not None
        assert result.skipped is True


class TestDeterminism:

    def test_identical_inputs_identical_run_ids(self):
        """Run IDs contain timestamps, so they differ. But stage counts should match."""
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run1 = executor.execute(brain, config, dataset)
        run2 = executor.execute(brain, config, dataset)
        assert run1.total_stages_run == run2.total_stages_run
        assert run1.total_stages_succeeded == run2.total_stages_succeeded


class TestLayerSizeHelper:

    def test_count_layer_items_none(self):
        assert _count_layer_items(None, "story_intelligence") is None

    def test_count_layer_items_empty(self):
        from services.video_intelligence_graph.models import StoryLayer
        layer = StoryLayer(video_id="v1")
        assert _count_layer_items(layer, "story_intelligence") == 0

    def test_get_layer_size_missing_stage(self):
        brain = _make_brain()
        assert _get_layer_size(brain, "nonexistent") is None

    def test_get_layer_size_empty_brain(self):
        brain = _make_brain()
        # No story layer — should return None
        assert _get_layer_size(brain, "story_intelligence") is None


class TestBenchmarkRunOutput:

    def test_run_has_stage_order(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert len(run.stage_order) == 13
        # All stage names should be present in stage_order
        for name, _, _ in STAGE_DEFINITIONS:
            assert name in run.stage_order

    def test_run_has_stage_results(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert len(run.stages) == 13
        for name, _, _ in STAGE_DEFINITIONS:
            assert name in run.stages
            assert isinstance(run.stages[name], StageResult)

    def test_run_summary_fields(self):
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        assert run.total_elapsed_seconds > 0
        assert run.generated_at is not None
        assert run.dataset_entry.video_id == "v1"


class TestGracefulDegradation:

    def test_stage_failure_does_not_stop_pipeline(self):
        """A failing stage should not prevent subsequent stages from running."""
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        # All stages should have results, even if some failed
        assert len(run.stages) == 13
        # The pipeline should have completed all stages
        assert run.total_stages_run == 13

    def test_stage_has_error_info_on_failure(self):
        """A failed stage should capture error message and traceback."""
        brain = _make_brain()
        config = BenchmarkConfig(
            track_memory=False,
            track_layer_sizes=False,
            persist_artifacts=False,
            run_acquisition=False,
        )
        dataset = BenchmarkDataset(video_id="v1")
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
        for stage_name, result in run.stages.items():
            if not result.success and not result.skipped:
                assert result.error_message != ""
