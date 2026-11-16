"""
orchestration/tasks/intelligence.py

V2 Intelligence Pipeline task — runs 6 core intelligence engines
in dependency order and persists each layer via the Video Intelligence Graph.

Chain position: transcription → intelligence → clip_detection

Pipeline stages (executed sequentially):
  1. Segment Intelligence  — semantic segmentation (depends on transcript + routing)
  2. Topic Intelligence    — topic clustering (depends on segments)
  3. Speaker Intelligence  — speaker profiling (depends on transcript + routing)
  4. Scene Intelligence    — scene classification (depends on segments + structure)
  5. Emotion Intelligence  — emotional energy estimation (depends on segments + features + speakers + scenes)
  6. Story Intelligence    — narrative understanding (depends on all prior layers)

Each stage saves its layer to the database before the next stage begins,
so even partial pipeline execution produces usable graph data.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from infrastructure.storage.path_resolver import (
    default_resolver as default_path_resolver,
)
from services.content_type_router.router import ContentTypeRouter
from services.emotion_intelligence.engine import EmotionIntelligenceEngine
from services.scene_intelligence.engine import SceneIntelligenceEngine
from services.segment_intelligence.engine import SegmentIntelligenceEngine
from services.speaker_intelligence.engine import SpeakerIntelligenceEngine
from services.story_intelligence.engine import StoryIntelligenceEngine
from services.topic_intelligence.engine import TopicIntelligenceEngine
from services.video_intelligence_graph.extraction import (
    extract_media_signals,
    summarize_extraction,
)
from services.video_intelligence_graph.models import FeatureLayer, StructureLayer, VideoBrain
from services.video_intelligence_graph.service import VideoIntelligenceGraphService

from .base import HorizonTask
from .dispatch import dispatch_next

# ── Module-level engine instances (stateless, reusable) ────────────────

_segment_engine = SegmentIntelligenceEngine()
_topic_engine = TopicIntelligenceEngine()
_speaker_engine = SpeakerIntelligenceEngine()
_scene_engine = SceneIntelligenceEngine()
_emotion_engine = EmotionIntelligenceEngine()
_story_engine = StoryIntelligenceEngine()


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.intelligence.run_pipeline",
    stage_name="intelligence",
)
def run_intelligence_pipeline(
    self,
    video_id: str,
    transcript_path: str,
    media_path: str | None = None,
) -> dict[str, Any]:
    """
    Celery task: Run media signal extraction and the 6 intelligence engines.

    Args:
        video_id: Deterministic video identifier.
        transcript_path: Path to JSON transcript artifact (passed through
            to clip_detection).
        media_path: Optional normalized media path. When omitted, the
            canonical normalized-video artifact path is resolved.

    Returns:
        dict with success, video_id, signal_extraction, stages_completed,
        duration_ms, error.
    """
    from orchestration.tasks.clip_detection import detect_clips_task as next_task

    start = time.monotonic()
    vig = VideoIntelligenceGraphService(repo=default_repository)
    stages_completed: list[str] = []
    signal_extraction: dict[str, Any] | None = None

    try:
        default_job_tracker.transition(video_id, "analyzing")
        default_job_tracker.update(
            video_id,
            progress=52.0,
            current_stage="intelligence",
        )
        default_storage_logger.info(
            "Intelligence pipeline started",
            extra={"video_id": video_id, "stage": "intelligence"},
        )

        signal_extraction = _extract_and_persist_signals(
            video_id=video_id,
            media_path=media_path,
            vig=vig,
        )

        brain = vig.load_all(video_id)

        if brain is None:
            brain = VideoBrain.assemble(video_id=video_id)

        # Stage 1 — Segment Intelligence
        _run_stage(
            "segment_intelligence",
            video_id,
            lambda: _segment_engine.segment(brain),
            lambda layer: vig.save_segments(video_id, layer),
            stages_completed,
        )

        brain = vig.load_all(video_id)

        # Stage 2 — Topic Intelligence
        _run_stage(
            "topic_intelligence",
            video_id,
            lambda: _topic_engine.cluster(brain),
            lambda layer: vig.save_topics(video_id, layer),
            stages_completed,
        )

        brain = vig.load_all(video_id)

        # Stage 3 — Speaker Intelligence
        _run_stage(
            "speaker_intelligence",
            video_id,
            lambda: _speaker_engine.profile(brain),
            lambda layer: vig.save_speakers(video_id, layer),
            stages_completed,
        )

        brain = vig.load_all(video_id)

        # Stage 4 — Scene Intelligence
        _run_stage(
            "scene_intelligence",
            video_id,
            lambda: _scene_engine.classify(brain),
            lambda layer: vig.save_scenes(video_id, layer),
            stages_completed,
        )

        brain = vig.load_all(video_id)

        # Stage 5 — Emotion Intelligence
        _run_stage(
            "emotion_intelligence",
            video_id,
            lambda: _emotion_engine.analyze(brain),
            lambda layer: vig.save_emotions(video_id, layer),
            stages_completed,
        )

        brain = vig.load_all(video_id)

        # Stage 6 — Story Intelligence
        _run_stage(
            "story_intelligence",
            video_id,
            lambda: _story_engine.analyze(brain),
            lambda layer: vig.save_story(video_id, layer),
            stages_completed,
        )

        duration_ms = (time.monotonic() - start) * 1000

        default_job_tracker.update(
            video_id,
            progress=62.0,
            current_stage="intelligence",
        )
        default_storage_logger.info(
            "Intelligence pipeline complete — dispatching clip detection",
            extra={
                "video_id": video_id,
                "stages": stages_completed,
                "signal_extraction": signal_extraction,
                "duration_ms": round(duration_ms, 1),
                "next_stage": "clip_detection",
            },
        )

        default_job_tracker.transition(video_id, "clip_detecting")
        dispatch_next(
            next_task,
            video_id=video_id,
            transcript_path=transcript_path,
        )

        return {
            "success": True,
            "video_id": video_id,
            "signal_extraction": signal_extraction,
            "stages_completed": stages_completed,
            "stage_count": len(stages_completed),
            "duration_ms": duration_ms,
            "error": None,
        }

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        error_msg = f"Intelligence pipeline failed at stage {len(stages_completed)+1}: {exc}"

        default_job_tracker.fail(video_id, error_msg)
        default_storage_logger.error(
            error_msg,
            extra={
                "video_id": video_id,
                "stages_completed": stages_completed,
                "signal_extraction": signal_extraction,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            },
        )

        return {
            "success": False,
            "video_id": video_id,
            "stages_completed": stages_completed,
            "signal_extraction": signal_extraction,
            "stage_count": len(stages_completed),
            "duration_ms": duration_ms,
            "error": error_msg,
        }


def _extract_and_persist_signals(
    *,
    video_id: str,
    media_path: str | None,
    vig: VideoIntelligenceGraphService,
) -> dict[str, Any]:
    """Extract genuine media signals and persist them before the engines run.

    A failed extraction does not erase a previously completed layer. The
    returned summary always states what was attempted, what was persisted,
    and which limitations applied.
    """
    resolved_path = _resolve_media_path(video_id, media_path)
    job = default_repository.get_job(video_id)
    duration_hint = getattr(job, "duration_seconds", None) if job is not None else None

    features, structure = extract_media_signals(
        resolved_path,
        duration_hint=duration_hint,
    )

    existing_features = vig.load_features(video_id)
    existing_structure = vig.load_structure(video_id)
    replace_features = _should_replace(existing_features, features)
    replace_structure = _should_replace(existing_structure, structure)

    if replace_features:
        vig.save_features(video_id, features)
    elif existing_features is not None:
        features = existing_features

    if replace_structure:
        vig.save_structure(video_id, structure)
    elif existing_structure is not None:
        structure = existing_structure

    routing_refreshed = False
    if features.analysis_status in ("completed", "partial"):
        routing_refreshed = _refresh_routing(video_id, vig)

    summary = summarize_extraction(features, structure)
    summary["media_path"] = str(resolved_path) if resolved_path is not None else None
    summary["persisted"] = {
        "features": replace_features,
        "structure": replace_structure,
    }
    summary["routing_refreshed"] = routing_refreshed

    default_storage_logger.info(
        "Media signal extraction complete",
        extra={
            "video_id": video_id,
            "media_path": summary["media_path"],
            "audio_status": features.analysis_status,
            "visual_status": structure.analysis_status,
            "speech_intervals": len(features.speech_intervals),
            "audio_events": len(features.audio_events),
            "prosody_points": len(features.prosody),
            "sampled_frames": structure.sampled_frame_count,
            "scene_cuts": structure.total_scene_cuts,
            "routing_refreshed": routing_refreshed,
        },
    )
    return summary


def _resolve_media_path(video_id: str, media_path: str | None) -> Path | None:
    """Resolve an explicit media path or the canonical normalized artifact."""
    if media_path:
        candidate = Path(media_path)
        if candidate.is_file():
            return candidate
    candidate = default_path_resolver.resolve(
        "normalized_video",
        video_id,
        "master.mp4",
    )
    if candidate.is_file():
        return candidate
    return None


def _should_replace(
    existing: FeatureLayer | StructureLayer | None,
    new: FeatureLayer | StructureLayer,
) -> bool:
    """Preserve a completed layer when the new extraction failed."""
    if existing is None:
        return True
    new_status = getattr(new, "analysis_status", "not_run")
    if new_status in ("completed", "partial"):
        return True
    old_status = getattr(existing, "analysis_status", "not_run")
    return old_status not in ("completed", "partial")


def _refresh_routing(
    video_id: str,
    vig: VideoIntelligenceGraphService,
) -> bool:
    """Recompute content routing from the populated graph layers."""
    try:
        brain = vig.load_all(video_id)
        routing = ContentTypeRouter().route(brain)
        vig.save_routing(video_id, routing)
        return True
    except Exception as exc:
        default_storage_logger.warning(
            "Content routing refresh failed after signal extraction",
            extra={
                "video_id": video_id,
                "stage": "intelligence",
                "error": str(exc),
            },
        )
        return False


def _run_stage(
    stage_name: str,
    video_id: str,
    run_fn: callable,
    save_fn: callable,
    stages_completed: list[str],
) -> None:
    """Run a single intelligence stage and persist its output.

    Args:
        stage_name: Human-readable stage name for logging.
        video_id: Video identifier for context.
        run_fn: Zero-arg callable that runs the engine and returns a layer.
        save_fn: One-arg callable that persists the layer via VIG service.
        stages_completed: Mutable list tracking completed stage names.

    Raises:
        RuntimeError: If the stage fails.
    """
    stage_start = time.monotonic()

    try:
        layer = run_fn()

        save_fn(layer)

        elapsed = (time.monotonic() - stage_start) * 1000
        stages_completed.append(stage_name)

        default_storage_logger.info(
            f"Stage {stage_name} completed",
            extra={
                "video_id": video_id,
                "stage": stage_name,
                "duration_ms": round(elapsed, 1),
            },
        )

    except Exception as exc:
        elapsed = (time.monotonic() - stage_start) * 1000
        default_storage_logger.error(
            f"Stage {stage_name} failed",
            extra={
                "video_id": video_id,
                "stage": stage_name,
                "duration_ms": round(elapsed, 1),
                "error": str(exc),
            },
        )
        raise RuntimeError(f"{stage_name} failed: {exc}") from exc
