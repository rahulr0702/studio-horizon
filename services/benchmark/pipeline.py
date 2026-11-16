"""
services/benchmark/pipeline.py

Studio Horizon Benchmark Pipeline Executor.

Executes the COMPLETE intelligence pipeline sequentially, capturing
per-stage timing, metrics, and artifacts. Each stage runs independently
with its own error boundary — one failure does not stop the pipeline.

Design:
  - Each stage is a stateless function: (brain, config) -> (brain, StageResult)
  - The executor iterates stages in order, capturing per-stage metrics.
  - Stages can be individually disabled via BenchmarkConfig.
  - Future parallel execution changes only the executor, not the stages.
  - The executor never modifies production data or state.
"""

from __future__ import annotations

import logging
import os
import time as time_module
import traceback
from datetime import datetime, timezone
from typing import Any, Optional

from services.video_intelligence_graph.models import VideoBrain

from .models import (
    BenchmarkArtifact,
    BenchmarkConfig,
    BenchmarkDataset,
    BenchmarkMetric,
    BenchmarkRun,
    StageResult,
)

logger = logging.getLogger(__name__)


# ── Stage definitions ─────────────────────────────────────────────────────

# Each stage is a tuple: (name, config_field, enabled_by_default)
STAGE_DEFINITIONS: list[tuple[str, str, bool]] = [
    ("acquisition", "run_acquisition", True),
    ("content_routing", "run_content_routing", True),
    ("segment_intelligence", "run_segment_intelligence", True),
    ("topic_intelligence", "run_topic_intelligence", True),
    ("speaker_intelligence", "run_speaker_intelligence", True),
    ("scene_intelligence", "run_scene_intelligence", True),
    ("emotion_intelligence", "run_emotion_intelligence", True),
    ("story_intelligence", "run_story_intelligence", True),
    ("candidate_generation", "run_candidate_generation", True),
    ("candidate_evaluation", "run_candidate_evaluation", True),
    ("candidate_ranking", "run_candidate_ranking", True),
    ("portfolio_selection", "run_portfolio_selection", True),
    ("boundary_refinement", "run_boundary_refinement", True),
]


# ── Memory tracking ───────────────────────────────────────────────────────

def _get_memory_mb() -> Optional[float]:
    """Get current process memory in MB, or None if unavailable."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except (ImportError, Exception):
        return None


# ── Layer size helper ─────────────────────────────────────────────────────

def _get_layer_size(brain: VideoBrain, stage_name: str) -> Optional[int]:
    """Get the cardinality of the output layer for a stage."""
    try:
        layer_map: dict[str, str] = {
            "content_routing": "routing",
            "segment_intelligence": "segments",
            "topic_intelligence": "topics",
            "speaker_intelligence": "speakers",
            "scene_intelligence": "scenes",
            "emotion_intelligence": "emotions",
            "story_intelligence": "story",
            "candidate_generation": "candidate_generation",
            "candidate_evaluation": "candidate_evaluation",
            "candidate_ranking": "candidate_ranking",
            "portfolio_selection": "portfolio_selection",
            "boundary_refinement": "boundary_refinement",
        }
        field_name = layer_map.get(stage_name)
        if field_name is None:
            return None
        layer = getattr(brain, field_name, None)
        if layer is None:
            return None
        return _count_layer_items(layer, stage_name)
    except Exception:
        return None


def _count_layer_items(layer: Any, stage_name: str) -> Optional[int]:
    """Count items in a layer based on its type."""
    if layer is None:
        return None
    if stage_name == "content_routing":
        return 1 if layer else 0
    if stage_name == "segment_intelligence":
        return len(getattr(layer, "segments", []))
    if stage_name == "topic_intelligence":
        return len(getattr(layer, "topics", []))
    if stage_name == "speaker_intelligence":
        return len(getattr(layer, "speakers", []))
    if stage_name == "scene_intelligence":
        return len(getattr(layer, "scenes", []))
    if stage_name == "emotion_intelligence":
        return len(getattr(layer, "segments", []))
    if stage_name == "story_intelligence":
        return len(getattr(layer, "beats", []))
    if stage_name == "candidate_generation":
        return len(getattr(layer, "candidates", []))
    if stage_name == "candidate_evaluation":
        return len(getattr(layer, "evaluations", []))
    if stage_name == "candidate_ranking":
        return len(getattr(layer, "ranked_candidates", []))
    if stage_name == "portfolio_selection":
        return len(getattr(layer, "selected_candidates", []))
    if stage_name == "boundary_refinement":
        return len(getattr(layer, "refined_clips", []))
    return None


# ── Single stage runner ───────────────────────────────────────────────────

def _run_stage(
    stage_name: str,
    brain: VideoBrain,
    config: BenchmarkConfig,
    dataset: BenchmarkDataset,
    artifact_dir: str,
    memory_before: Optional[float],
) -> tuple[VideoBrain, StageResult]:
    """Execute a single pipeline stage, returning (updated_brain, result)."""
    started_at = datetime.now(timezone.utc)
    stage_start = time_module.perf_counter()
    stage_result = StageResult(
        stage_name=stage_name,
        started_at=started_at,
    )

    memory_start = _get_memory_mb() if config.track_memory and memory_before is None else memory_before

    try:
        brain = _execute_stage(stage_name, brain, dataset)
        elapsed = time_module.perf_counter() - stage_start
        memory_end = _get_memory_mb() if config.track_memory else None

        stage_result.success = True
        stage_result.elapsed_seconds = round(elapsed, 6)
        stage_result.memory_mb = round(memory_end or 0, 2) if memory_end else None
        stage_result.completed_at = datetime.now(timezone.utc)

        # Layer size
        if config.track_layer_sizes:
            layer_size = _get_layer_size(brain, stage_name)
            if layer_size is not None:
                stage_result.layer_size = layer_size
                stage_result.layer_type = f"{stage_name}_layer"

        # Collect metrics
        stage_result.metrics = _collect_stage_metrics(
            stage_name, brain, elapsed, memory_start, memory_end,
        )

        # Persist artifacts
        if config.persist_artifacts and artifact_dir:
            stage_result.artifacts = _persist_stage_artifact(
                stage_name, brain, artifact_dir,
            )

    except Exception as exc:
        elapsed = time_module.perf_counter() - stage_start
        stage_result.success = False
        stage_result.elapsed_seconds = round(elapsed, 6)
        stage_result.error_message = f"{type(exc).__name__}: {exc}"
        stage_result.error_traceback = traceback.format_exc()
        stage_result.completed_at = datetime.now(timezone.utc)
        logger.error(
            "Benchmark stage %s failed: %s", stage_name, stage_result.error_message,
        )

    return brain, stage_result


def _execute_stage(stage_name: str, brain: VideoBrain, dataset: BenchmarkDataset) -> VideoBrain:
    """Execute a single stage's logic using the module's engine."""
    if stage_name == "acquisition":
        logger.info("Stage %s: skipped (acquisition not in benchmark scope)", stage_name)
        return brain

    if stage_name == "content_routing":
        from services.content_type_router.router import ContentTypeRouter
        engine = ContentTypeRouter()
        result = engine.route(brain)
        brain.routing = result
        return brain

    if stage_name == "segment_intelligence":
        from services.segment_intelligence.engine import SegmentIntelligenceEngine
        engine = SegmentIntelligenceEngine()
        result = engine.segment(brain)
        brain.segments = result
        return brain

    if stage_name == "topic_intelligence":
        from services.topic_intelligence.engine import TopicIntelligenceEngine
        engine = TopicIntelligenceEngine()
        result = engine.cluster(brain)
        brain.topics = result
        return brain

    if stage_name == "speaker_intelligence":
        from services.speaker_intelligence.engine import SpeakerIntelligenceEngine
        engine = SpeakerIntelligenceEngine()
        result = engine.profile(brain)
        brain.speakers = result
        return brain

    if stage_name == "scene_intelligence":
        from services.scene_intelligence.engine import SceneIntelligenceEngine
        engine = SceneIntelligenceEngine()
        result = engine.classify(brain)
        brain.scenes = result
        return brain

    if stage_name == "emotion_intelligence":
        from services.emotion_intelligence.engine import EmotionIntelligenceEngine
        engine = EmotionIntelligenceEngine()
        result = engine.analyze(brain)
        brain.emotions = result
        return brain

    if stage_name == "story_intelligence":
        from services.story_intelligence.engine import StoryIntelligenceEngine
        engine = StoryIntelligenceEngine()
        result = engine.analyze(brain)
        brain.story = result
        return brain

    if stage_name == "candidate_generation":
        from services.candidate_generation.engine import CandidateGenerationEngine
        engine = CandidateGenerationEngine()
        result = engine.generate(brain)
        brain.candidate_generation = result
        return brain

    if stage_name == "candidate_evaluation":
        from services.candidate_evaluation.engine import CandidateEvaluationEngine
        engine = CandidateEvaluationEngine()
        result = engine.evaluate(brain, cg_layer=brain.candidate_generation)
        brain.candidate_evaluation = result
        return brain

    if stage_name == "candidate_ranking":
        from services.candidate_ranking.engine import CandidateRankingEngine
        engine = CandidateRankingEngine()
        result = engine.rank(brain, cg_layer=brain.candidate_generation, ce_layer=brain.candidate_evaluation)
        brain.candidate_ranking = result
        return brain

    if stage_name == "portfolio_selection":
        from services.portfolio_selection.engine import PortfolioSelectionEngine
        engine = PortfolioSelectionEngine()
        result = engine.select(
            brain,
            ranking_layer=brain.candidate_ranking,
            ce_layer=brain.candidate_evaluation,
            cg_layer=brain.candidate_generation,
        )
        brain.portfolio_selection = result
        return brain

    if stage_name == "boundary_refinement":
        from services.boundary_refinement.engine import BoundaryRefinementEngine
        engine = BoundaryRefinementEngine()
        result = engine.refine(
            brain,
            portfolio_layer=brain.portfolio_selection,
            cg_layer=brain.candidate_generation,
        )
        brain.boundary_refinement = result
        return brain

    logger.warning("Unknown stage: %s — skipping", stage_name)
    return brain


def _collect_stage_metrics(
    stage_name: str,
    brain: VideoBrain,
    elapsed: float,
    memory_before: Optional[float],
    memory_after: Optional[float],
) -> list[BenchmarkMetric]:
    """Collect standard metrics for a completed stage."""
    metrics: list[BenchmarkMetric] = []

    metrics.append(BenchmarkMetric(
        name=f"{stage_name}.latency_seconds",
        value=round(elapsed, 6),
        unit="s",
        stage=stage_name,
        tags=["latency", stage_name],
        description=f"Wall-clock time for {stage_name}",
    ))

    if memory_before is not None and memory_after is not None:
        metrics.append(BenchmarkMetric(
            name=f"{stage_name}.memory_mb",
            value=round(memory_after, 2),
            unit="MB",
            stage=stage_name,
            tags=["memory", stage_name],
            description=f"Memory after {stage_name}",
        ))
        metrics.append(BenchmarkMetric(
            name=f"{stage_name}.memory_delta_mb",
            value=round(memory_after - memory_before, 2),
            unit="MB",
            stage=stage_name,
            tags=["memory", stage_name, "delta"],
            description=f"Memory change during {stage_name}",
        ))

    layer_size = _get_layer_size(brain, stage_name)
    if layer_size is not None:
        metrics.append(BenchmarkMetric(
            name=f"{stage_name}.layer_size",
            value=float(layer_size),
            unit="count",
            stage=stage_name,
            tags=["layer_size", stage_name],
            description=f"Output layer cardinality for {stage_name}",
        ))

    return metrics


def _persist_stage_artifact(
    stage_name: str,
    brain: VideoBrain,
    artifact_dir: str,
) -> list[BenchmarkArtifact]:
    """Persist a stage's output layer as a JSON artifact file."""
    artifacts: list[BenchmarkArtifact] = []

    layer_map: dict[str, tuple[str, str]] = {
        "content_routing": ("routing", "content_routing_result"),
        "segment_intelligence": ("segments", "segment_layer"),
        "topic_intelligence": ("topics", "topic_layer"),
        "speaker_intelligence": ("speakers", "speaker_layer"),
        "scene_intelligence": ("scenes", "scene_layer"),
        "emotion_intelligence": ("emotions", "emotion_layer"),
        "story_intelligence": ("story", "story_layer"),
        "candidate_generation": ("candidate_generation", "candidate_generation_layer"),
        "candidate_evaluation": ("candidate_evaluation", "candidate_evaluation_layer"),
        "candidate_ranking": ("candidate_ranking", "candidate_ranking_layer"),
        "portfolio_selection": ("portfolio_selection", "portfolio_selection_layer"),
        "boundary_refinement": ("boundary_refinement", "boundary_refinement_layer"),
    }

    entry = layer_map.get(stage_name)
    if entry is None:
        return artifacts

    field_name, artifact_type = entry
    layer = getattr(brain, field_name, None)
    if layer is None:
        return artifacts

    try:
        os.makedirs(artifact_dir, exist_ok=True)
        file_name = f"{stage_name}_{brain.video_id}.json"
        file_path = os.path.join(artifact_dir, file_name)

        with open(file_path, "w", encoding="utf-8") as f:
            import json
            json.dump(layer.model_dump(mode="json"), f, indent=2, default=str)

        file_size = os.path.getsize(file_path)
        artifacts.append(BenchmarkArtifact(
            file_path=file_path,
            artifact_type=artifact_type,
            stage=stage_name,
            file_size_bytes=file_size,
            mime_type="application/json",
        ))
    except Exception as exc:
        logger.warning("Failed to persist artifact for %s: %s", stage_name, exc)

    return artifacts


# ── Main pipeline executor ────────────────────────────────────────────────

class BenchmarkPipelineExecutor:
    """Executes the Studio Horizon intelligence pipeline for benchmarking.

    Runs every enabled stage in order, capturing timing, metrics, and
    artifacts. Stages are independent — one failure does not block the
    next.

    Usage:
        executor = BenchmarkPipelineExecutor()
        run = executor.execute(brain, config, dataset)
    """

    def execute(
        self,
        brain: VideoBrain,
        config: BenchmarkConfig,
        dataset: BenchmarkDataset,
        artifact_dir: str = "",
    ) -> BenchmarkRun:
        """Execute the full pipeline and return a BenchmarkRun.

        Args:
            brain: Initial VideoBrain (must at least have video_id and metadata).
            config: Benchmark configuration controlling which stages run.
            dataset: Dataset entry describing the video under test.
            artifact_dir: Directory to persist layer artifacts (empty = no persistence).

        Returns:
            Complete BenchmarkRun with all stage results and aggregate metrics.
        """
        run_start = time_module.perf_counter()
        run_id = f"bench_{dataset.video_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

        stages: dict[str, StageResult] = {}
        stage_order: list[str] = []
        all_metrics: list[BenchmarkMetric] = []
        all_artifacts: list[BenchmarkArtifact] = []
        total_succeeded = 0
        total_failed = 0
        total_skipped = 0

        # Resolve artifact directory
        effective_artifact_dir = artifact_dir or config.artifact_output_dir
        if effective_artifact_dir:
            os.makedirs(effective_artifact_dir, exist_ok=True)

        memory_before = _get_memory_mb() if config.track_memory else None

        # Execute each stage
        for stage_name, config_field, _ in STAGE_DEFINITIONS:
            enabled = getattr(config, config_field, True)

            if not enabled:
                stage_order.append(stage_name)
                stages[stage_name] = StageResult(
                    stage_name=stage_name,
                    skipped=True,
                    completed_at=datetime.now(timezone.utc),
                )
                total_skipped += 1
                continue

            # Run the stage
            brain, result = _run_stage(
                stage_name, brain, config, dataset,
                effective_artifact_dir, memory_before,
            )
            stage_order.append(stage_name)
            stages[stage_name] = result

            if result.success:
                total_succeeded += 1
            else:
                total_failed += 1

            all_metrics.extend(result.metrics)
            all_artifacts.extend(result.artifacts)

            # Update memory baseline for next stage
            if config.track_memory and result.memory_mb is not None:
                memory_before = result.memory_mb

        total_elapsed = time_module.perf_counter() - run_start

        # Collect engine versions
        engine_versions: dict[str, str] = {}
        for stage_name in stage_order:
            layer = _get_layer_for_stage(brain, stage_name)
            if layer is not None:
                ver = getattr(layer, "engine_version", None)
                if ver:
                    engine_versions[stage_name] = ver

        # Collect schema versions
        schema_versions: dict[str, int] = {}
        for stage_name in stage_order:
            layer = _get_layer_for_stage(brain, stage_name)
            if layer is not None:
                sv = getattr(layer, "schema_version", None)
                if sv:
                    schema_versions[stage_name] = sv
        # Root brain schema version
        schema_versions["video_brain"] = getattr(brain, "schema_version", 1)

        # Pipeline-level aggregate metrics
        all_metrics.append(BenchmarkMetric(
            name="pipeline.total_latency_seconds",
            value=round(total_elapsed, 6),
            unit="s",
            stage="pipeline",
            tags=["latency", "pipeline"],
            description="Total pipeline wall-clock time",
        ))
        all_metrics.append(BenchmarkMetric(
            name="pipeline.total_stages_run",
            value=float(len(stage_order)),
            unit="count",
            stage="pipeline",
            tags=["pipeline", "summary"],
            description="Total stages in pipeline definition",
        ))
        all_metrics.append(BenchmarkMetric(
            name="pipeline.stages_succeeded",
            value=float(total_succeeded),
            unit="count",
            stage="pipeline",
            tags=["pipeline", "summary"],
        ))
        all_metrics.append(BenchmarkMetric(
            name="pipeline.stages_failed",
            value=float(total_failed),
            unit="count",
            stage="pipeline",
            tags=["pipeline", "summary"],
        ))
        all_metrics.append(BenchmarkMetric(
            name="pipeline.stages_skipped",
            value=float(total_skipped),
            unit="count",
            stage="pipeline",
            tags=["pipeline", "summary"],
        ))

        error_summary = _build_error_summary(stages)

        run = BenchmarkRun(
            run_id=run_id,
            config=config,
            dataset_entry=dataset,
            stages=stages,
            stage_order=stage_order,
            metrics=all_metrics,
            artifacts=all_artifacts,
            engine_versions=engine_versions,
            schema_versions=schema_versions,
            git_commit=config.git_commit,
            platform_info=config.platform_info,
            total_elapsed_seconds=round(total_elapsed, 6),
            total_stages_run=len(stage_order),
            total_stages_succeeded=total_succeeded,
            total_stages_failed=total_failed,
            total_stages_skipped=total_skipped,
            all_succeeded=total_failed == 0,
            error_summary=error_summary,
        )
        return run


def _get_layer_for_stage(brain: VideoBrain, stage_name: str) -> Any:
    """Get the output layer for a completed stage from the brain."""
    attr_map: dict[str, str] = {
        "content_routing": "routing",
        "segment_intelligence": "segments",
        "topic_intelligence": "topics",
        "speaker_intelligence": "speakers",
        "scene_intelligence": "scenes",
        "emotion_intelligence": "emotions",
        "story_intelligence": "story",
        "candidate_generation": "candidate_generation",
        "candidate_evaluation": "candidate_evaluation",
        "candidate_ranking": "candidate_ranking",
        "portfolio_selection": "portfolio_selection",
        "boundary_refinement": "boundary_refinement",
    }
    attr = attr_map.get(stage_name)
    if attr is None:
        return None
    return getattr(brain, attr, None)


def _build_error_summary(stages: dict[str, StageResult]) -> str:
    """Build a concise error summary from failed stages."""
    failed = [s for s in stages.values() if not s.success and not s.skipped]
    if not failed:
        return ""
    parts: list[str] = []
    for fs in failed:
        parts.append(f"[{fs.stage_name}] {fs.error_message}")
    return "; ".join(parts)
