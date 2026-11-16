"""
services/candidate_generation/engine.py

Candidate Generation Engine — Studio Horizon's FIRST decision-making module.

Decides "which moments deserve consideration as potential clips?"
by running multiple independent generation strategies over all
available intelligence layers, deduplicating overlapping candidates,
and producing a rich pool for downstream ranking.

Pipeline:
   1. Run all enabled generation strategies (Story, Emotion, Topic,
      Speaker, Scene, Hybrid)
   2. Merge overlapping candidates from different strategies
   3. Build GenerationProfile aggregates
   4. Return CandidateGenerationLayer

Each strategy is independently replaceable — future ML models can
replace individual strategies without affecting others.
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from .models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationConfig,
    GenerationProfile,
    GenerationStrategyType,
    StrategySummary,
)
from .strategies import (
    generate_story_candidates,
    generate_emotion_candidates,
    generate_topic_candidates,
    generate_speaker_candidates,
    generate_scene_candidates,
    generate_hybrid_candidates,
    _reset_counter,
)

logger = logging.getLogger(__name__)


# ── Overlap detection and merging ────────────────────────────────────

def _overlap_ratio(a: CandidateClip, b: CandidateClip) -> float:
    """Compute IoU of two candidates' time ranges."""
    start = max(a.start_time, b.start_time)
    end = min(a.end_time, b.end_time)
    if end <= start:
        return 0.0
    intersection = end - start
    union = max(a.end_time, b.end_time) - min(a.start_time, b.start_time)
    if union <= 0:
        return 0.0
    return intersection / union


def _merge_candidates(
    a: CandidateClip,
    b: CandidateClip,
) -> CandidateClip:
    """Merge two overlapping candidates into one."""
    start = min(a.start_time, b.start_time)
    end = max(a.end_time, b.end_time)

    merged_strategies = list(set(a.generation_strategies_used + b.generation_strategies_used))

    merged_segments = list(set(a.referenced_segment_ids + b.referenced_segment_ids))
    merged_story_beats = list(set(a.referenced_story_beat_ids + b.referenced_story_beat_ids))
    merged_topics = list(set(a.referenced_topic_ids + b.referenced_topic_ids))
    merged_speakers = list(set(a.referenced_speaker_ids + b.referenced_speaker_ids))
    merged_scenes = list(set(a.referenced_scene_ids + b.referenced_scene_ids))
    merged_emotions = list(set(a.referenced_emotion_segment_ids + b.referenced_emotion_segment_ids))

    confidence = max(a.generation_confidence, b.generation_confidence)
    reason = f"Merged: {a.generation_reason} | {b.generation_reason}"

    evidence = dict(a.supporting_evidence)
    evidence.update(b.supporting_evidence)
    evidence["merged_from"] = [a.candidate_id, b.candidate_id]

    metadata = dict(a.metadata)
    metadata.update(b.metadata)

    return CandidateClip(
        candidate_id=a.candidate_id,  # keep first ID
        video_id=a.video_id,
        start_time=round(start, 4),
        end_time=round(end, 4),
        referenced_segment_ids=merged_segments,
        referenced_story_beat_ids=merged_story_beats,
        referenced_topic_ids=merged_topics,
        referenced_speaker_ids=merged_speakers,
        referenced_scene_ids=merged_scenes,
        referenced_emotion_segment_ids=merged_emotions,
        generation_strategies_used=merged_strategies,
        generation_reason=reason,
        supporting_evidence=evidence,
        generation_confidence=round(confidence, 4),
        metadata=metadata,
    )


def _deduplicate(
    candidates: list[CandidateClip],
    overlap_threshold: float,
) -> list[CandidateClip]:
    """Merge candidates that overlap beyond the threshold."""
    if len(candidates) <= 1:
        return candidates

    merged = list(candidates)
    any_merged = True

    while any_merged:
        any_merged = False
        new_list: list[CandidateClip] = []

        for i, a in enumerate(merged):
            if a is None:
                continue
            for j, b in enumerate(merged):
                if b is None or i == j:
                    continue
                ratio = _overlap_ratio(a, b)
                if ratio >= overlap_threshold:
                    a = _merge_candidates(a, b)
                    merged[j] = None
                    any_merged = True
            new_list.append(a)

        merged = [c for c in new_list if c is not None]

    return merged


# ── Profile building ─────────────────────────────────────────────────

def _build_profile(
    candidates: list[CandidateClip],
    video_id: str,
    strategy_summaries: list[StrategySummary],
    brain: VideoBrain,
) -> GenerationProfile:
    """Build aggregated profile from candidates."""
    if not candidates:
        return GenerationProfile(video_id=video_id)

    total_dur = sum(c.duration for c in candidates)
    avg_dur = total_dur / len(candidates)

    all_seg_ids: set[str] = set()
    all_beat_ids: set[str] = set()
    all_topic_ids: set[str] = set()
    all_speaker_ids: set[str] = set()
    all_scene_ids: set[str] = set()

    for c in candidates:
        all_seg_ids.update(c.referenced_segment_ids)
        all_beat_ids.update(c.referenced_story_beat_ids)
        all_topic_ids.update(c.referenced_topic_ids)
        all_speaker_ids.update(c.referenced_speaker_ids)
        all_scene_ids.update(c.referenced_scene_ids)

    # Temporal coverage: duration of union of all candidate time ranges / total video duration
    total_duration = 0.0
    meta = getattr(brain, "metadata", None)
    if meta is not None:
        total_duration = getattr(meta, "duration_seconds", 0.0) or 0.0

    if total_duration > 0 and candidates:
        sorted_c = sorted(candidates, key=lambda c: c.start_time)
        covered = 0.0
        curr_start = sorted_c[0].start_time
        curr_end = sorted_c[0].end_time
        for c in sorted_c[1:]:
            if c.start_time <= curr_end:
                curr_end = max(curr_end, c.end_time)
            else:
                covered += curr_end - curr_start
                curr_start = c.start_time
                curr_end = c.end_time
        covered += curr_end - curr_start
        coverage_ratio = min(covered / total_duration, 1.0)
    else:
        coverage_ratio = 0.0

    return GenerationProfile(
        video_id=video_id,
        total_candidates=len(candidates),
        strategies_used=[s.strategy_type.value for s in strategy_summaries if s.candidates_generated > 0],
        strategy_summaries=strategy_summaries,
        total_duration_seconds=round(total_dur, 4),
        average_candidate_duration=round(avg_dur, 4),
        temporal_coverage_ratio=round(coverage_ratio, 4),
        unique_segments_referenced=len(all_seg_ids),
        unique_story_beats_referenced=len(all_beat_ids),
        unique_topics_referenced=len(all_topic_ids),
        unique_speakers_referenced=len(all_speaker_ids),
        unique_scenes_referenced=len(all_scene_ids),
        has_candidates=True,
    )


# ── Main engine class ────────────────────────────────────────────────

class CandidateGenerationEngine:
    """Orchestrates candidate generation for one video.

    Runs all enabled strategies, deduplicates, builds profile, and
    returns a CandidateGenerationLayer.

    Usage:
        engine = CandidateGenerationEngine(config=my_config)
        layer = engine.generate(brain)

    Stateless and reusable — call generate() for each video.
    """

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self._config = config or GenerationConfig()

    def generate(self, brain: VideoBrain) -> CandidateGenerationLayer:
        """Run the full candidate generation pipeline.

        Pipeline:
          1. Run all enabled strategies
          2. Collect and deduplicate candidates
          3. Build profile
          4. Return CandidateGenerationLayer

        Never raises — missing layers produce empty results.
        """
        start_time = time_module.perf_counter()
        video_id = brain.video_id

        _reset_counter(video_id)

        # Stage 1: Run strategies
        strategy_runners: list[tuple[str, bool, str]] = [
            ("story", self._config.enable_story_strategy, "Story strategy"),
            ("emotion", self._config.enable_emotion_strategy, "Emotion strategy"),
            ("topic", self._config.enable_topic_strategy, "Topic strategy"),
            ("speaker", self._config.enable_speaker_strategy, "Speaker strategy"),
            ("scene", self._config.enable_scene_strategy, "Scene strategy"),
            ("hybrid", self._config.enable_hybrid_strategy, "Hybrid strategy"),
        ]

        all_candidates: list[CandidateClip] = []
        strategy_summaries: list[StrategySummary] = []
        strategies_run: list[str] = []

        for name, enabled, label in strategy_runners:
            if not enabled:
                strategy_summaries.append(StrategySummary(
                    strategy_type=self._get_strategy_type(name),
                    candidates_generated=0,
                    explanation=f"{label} disabled",
                ))
                continue

            try:
                candidates = self._run_strategy(name, brain, video_id)
                all_candidates.extend(candidates)
                strategies_run.append(name)

                stype = self._get_strategy_type(name)
                strategy_summaries.append(StrategySummary(
                    strategy_type=stype,
                    candidates_generated=len(candidates),
                    explanation=f"{label}: {len(candidates)} candidates generated",
                ))
                logger.info(
                    "CG strategy=%s video=%s candidates=%d",
                    name, video_id, len(candidates),
                )
            except Exception:
                logger.exception("CG strategy=%s video=%s failed", name, video_id)
                stype = self._get_strategy_type(name)
                strategy_summaries.append(StrategySummary(
                    strategy_type=stype,
                    candidates_generated=0,
                    explanation=f"{label} failed with error",
                ))

        # Stage 2: Deduplicate
        all_candidates = _deduplicate(all_candidates, self._config.overlap_threshold_for_merge)

        # Enforce max total
        all_candidates = all_candidates[:self._config.max_candidates_total]

        # Stage 3: Build profile
        profile = _build_profile(all_candidates, video_id, strategy_summaries, brain)

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "CG complete video=%s strategies=%d candidates=%d elapsed=%.4fs",
            video_id, len(strategies_run), len(all_candidates), elapsed,
        )

        return CandidateGenerationLayer(
            schema_version=1,
            video_id=video_id,
            candidates=all_candidates,
            profile=profile,
            total_candidates=len(all_candidates),
            strategies_run=strategies_run,
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )

    def _run_strategy(
        self,
        name: str,
        brain: VideoBrain,
        video_id: str,
    ) -> list[CandidateClip]:
        """Run a single strategy by name."""
        runners = {
            "story": generate_story_candidates,
            "emotion": generate_emotion_candidates,
            "topic": generate_topic_candidates,
            "speaker": generate_speaker_candidates,
            "scene": generate_scene_candidates,
            "hybrid": generate_hybrid_candidates,
        }
        runner = runners.get(name)
        if runner is None:
            return []
        return runner(brain, self._config, video_id)

    def _get_strategy_type(self, name: str) -> GenerationStrategyType:
        mapping = {
            "story": GenerationStrategyType.STORY_HOOK,
            "emotion": GenerationStrategyType.EMOTION_PEAK,
            "topic": GenerationStrategyType.TOPIC_CHANGE,
            "speaker": GenerationStrategyType.SPEAKER_GUEST_RESPONSE,
            "scene": GenerationStrategyType.SCENE_VISUAL_CHANGE,
            "hybrid": GenerationStrategyType.HYBRID_STORY_EMOTION_SPEAKER,
        }
        return mapping.get(name, GenerationStrategyType.STORY_HOOK)
