"""
services/segment_intelligence/engine.py

Segment Intelligence Engine — hierarchical semantic segmentation of videos.

Takes a populated VideoBrain, runs deterministic signal extractors,
fuses boundary signals using ContentProcessingProfile-derived weights,
and produces a SegmentLayer with typed, hierarchical segments.

Design:
  - Pure function pipeline: extract → fuse → score → build → assemble
  - Signal weights come from the ContentProcessingProfile in brain.routing
  - Falls back to default weights when routing is unavailable
  - Never raises — all missing data produces empty segments
  - V1 uses word-overlap similarity, speaker tracking, pause detection,
    scene cuts, and prosody changes — no external ML required
  - Future ML replacement: swap extractor implementations and/or the
    fusion function while keeping the same SegmentLayer output contract
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.video_intelligence_graph.models import TimeRange

from .models import (
    BoundaryType,
    SegmentBoundary,
    SegmentConfig,
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)
from .signals import BoundarySignal, extract_all_signals

logger = logging.getLogger(__name__)

# ── Default signal weights (used when no ContentProcessingProfile) ─────

DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "semantic_shift": 0.35,
    "speaker_change": 0.25,
    "pause": 0.15,
    "scene_cut": 0.12,
    # A structure-segment start is not a visual cut. It keeps the old
    # scene_cut weight so genuine structural starts retain their contribution,
    # but it is classified as STRUCTURAL below.
    "segment_boundary": 0.12,
    "prosody_change": 0.08,
    "chapter_marker": 0.05,
}

# Map ContentProcessingProfile fields to signal weights
PROFILE_TO_SIGNAL_WEIGHT: dict[str, list[str]] = {
    "transcript_weight": ["semantic_shift"],
    "conversation_weight": ["speaker_change", "pause"],
    "scene_weight": ["scene_cut", "segment_boundary"],
    "emotion_weight": ["prosody_change"],
}

# Map signal types to BoundaryType enums
SIGNAL_TO_BOUNDARY_TYPE: dict[str, BoundaryType] = {
    "semantic_shift": BoundaryType.SOFT,
    "speaker_change": BoundaryType.SPEAKER,
    "pause": BoundaryType.HARD,
    "scene_cut": BoundaryType.VISUAL,
    "segment_boundary": BoundaryType.STRUCTURAL,
    "prosody_change": BoundaryType.EMOTIONAL,
    "chapter_marker": BoundaryType.STRUCTURAL,
}


def _derive_signal_weights(
    brain: VideoBrain,
) -> dict[str, float]:
    """Derive signal weights from the brain's ContentProcessingProfile
    (if available) or fall back to DEFAULT_SIGNAL_WEIGHTS.

    Profile fields are mapped to signal types via PROFILE_TO_SIGNAL_WEIGHT.
    A profile weight of 0.5 is the neutral default — values above 0.5
    amplify the signal, values below dampen it.
    """
    weights = dict(DEFAULT_SIGNAL_WEIGHTS)

    profile = None
    if brain.routing is not None and brain.routing.processing_profile is not None:
        profile = brain.routing.processing_profile

    if profile is None:
        return weights

    for profile_field, signal_names in PROFILE_TO_SIGNAL_WEIGHT.items():
        profile_value = getattr(profile, profile_field, None)
        if profile_value is None:
            continue
        scale = profile_value / 0.5  # 0.5 is neutral
        for sig_name in signal_names:
            if sig_name in weights:
                weights[sig_name] = max(0.0, min(1.0, weights[sig_name] * scale))

    return weights


def _fuse_boundaries(
    all_signals: dict[str, list[BoundarySignal]],
    signal_weights: dict[str, float],
    config: SegmentConfig,
    duration_seconds: float,
) -> list[SegmentBoundary]:
    """Fuse signals into scored boundaries.

    Groups signals by time proximity (within 1 second window), computes
    a weighted strength score, classifies boundary types, and filters
    by min_boundary_strength. Also inserts TIME boundaries for segments
    that would exceed max_segment_duration.
    """
    # Collect all candidate boundary events with their weights
    candidates: list[tuple[float, float, BoundaryType, str, dict[str, float]]] = []

    for sig_type, sig_list in all_signals.items():
        weight = signal_weights.get(sig_type, 0.0)
        boundary_type = SIGNAL_TO_BOUNDARY_TYPE.get(sig_type, BoundaryType.SOFT)

        for sig in sig_list:
            candidates.append((
                sig.time,
                sig.strength * weight,
                boundary_type,
                sig.label,
                {sig_type: sig.strength},
            ))

    if not candidates:
        return []

    # Sort by time
    candidates.sort(key=lambda x: x[0])

    # Group nearby candidates (within 1s window)
    fused: list[SegmentBoundary] = []
    window_start = 0

    while window_start < len(candidates):
        ref_time = candidates[window_start][0]
        group_end = window_start + 1

        while group_end < len(candidates) and abs(candidates[group_end][0] - ref_time) <= 1.0:
            group_end += 1

        # Fuse the group
        total_strength = 0.0
        combined_types: set[BoundaryType] = set()
        combined_signals: dict[str, float] = {}
        labels: list[str] = []

        for i in range(window_start, group_end):
            _, strength, btype, label, sigs = candidates[i]
            total_strength += strength
            combined_types.add(btype)
            combined_signals.update(sigs)
            if label:
                labels.append(label)

        fused.append(SegmentBoundary(
            time=ref_time,
            boundary_types=sorted(combined_types, key=lambda x: x.value),
            strength=min(1.0, total_strength),
            signals=combined_signals,
            label="; ".join(labels[:3]) if labels else None,
        ))

        window_start = group_end

    # Filter by min strength
    fused = [b for b in fused if b.strength >= config.min_boundary_strength]

    # Classify HARD vs SOFT
    for b in fused:
        has_hard_signal = any(
            bt in (BoundaryType.HARD, BoundaryType.STRUCTURAL, BoundaryType.SPEAKER, BoundaryType.VISUAL)
            for bt in b.boundary_types
        )
        if not has_hard_signal and b.strength > 0.3:
            b.boundary_types.append(BoundaryType.SOFT)

    # Insert TIME boundaries to respect max_segment_duration
    if duration_seconds > 0 and fused:
        time_boundaries: list[SegmentBoundary] = []
        prev_time = 0.0
        for b in fused:
            if b.time - prev_time > config.max_segment_duration:
                num_splits = int((b.time - prev_time) / config.max_segment_duration)
                for i in range(1, num_splits + 1):
                    t = prev_time + i * config.max_segment_duration
                    if t < b.time:
                        time_boundaries.append(SegmentBoundary(
                            time=t,
                            boundary_types=[BoundaryType.TIME],
                            strength=0.4,
                            signals={"time_limit": 1.0},
                            label=f"max_duration={config.max_segment_duration}s",
                        ))
            prev_time = b.time

        fused.extend(time_boundaries)
        fused.sort(key=lambda x: x.time)

    return fused


def _build_segments(
    boundaries: list[SegmentBoundary],
    brain: VideoBrain,
    config: SegmentConfig,
) -> list[SemanticSegment]:
    """Build SemanticSegments from scored boundaries.

    Creates one segment per interval between consecutive boundaries.
    Each segment inherits the boundary types of its left boundary.
    Transcript excerpts and speakers are attached when available.
    """
    segments: list[SemanticSegment] = []

    if not boundaries:
        duration = 0.0
        if brain.metadata and brain.metadata.duration_seconds:
            duration = brain.metadata.duration_seconds
        elif brain.transcript and brain.transcript.segments:
            duration = brain.transcript.segments[-1].end

        segments.append(SemanticSegment(
            segment_id=f"{brain.video_id}_seg_0",
            video_id=brain.video_id,
            segment_index=0,
            time_range=TimeRange(start=0.0, end=duration),
            segment_type=SegmentType.STRUCTURAL,
            description="Full video (no boundaries detected)",
        ))
        return segments

    boundaries_sorted = sorted(boundaries, key=lambda x: x.time)

    # Add an implicit boundary at t=0
    all_boundaries = [SegmentBoundary(time=0.0, boundary_types=[BoundaryType.STRUCTURAL], strength=1.0)]
    all_boundaries.extend(boundaries_sorted)

    duration = max(b.time for b in all_boundaries) + 30.0
    if brain.metadata and brain.metadata.duration_seconds:
        duration = brain.metadata.duration_seconds
    elif brain.transcript and brain.transcript.segments:
        duration = max(duration, brain.transcript.segments[-1].end)

    prev_boundary = all_boundaries[0]
    for i in range(1, len(all_boundaries)):
        curr_boundary = all_boundaries[i]

        seg_start = prev_boundary.time
        seg_end = curr_boundary.time

        if seg_end - seg_start < config.min_segment_duration:
            continue

        # Determine segment type from boundary types
        btypes = prev_boundary.boundary_types
        if BoundaryType.STRUCTURAL in btypes:
            seg_type = SegmentType.STRUCTURAL
        elif BoundaryType.SPEAKER in btypes:
            seg_type = SegmentType.SPEAKER
        elif BoundaryType.VISUAL in btypes:
            seg_type = SegmentType.SCENE
        elif BoundaryType.EMOTIONAL in btypes:
            seg_type = SegmentType.EMOTION
        else:
            seg_type = SegmentType.TOPIC

        # Find transcript excerpt
        excerpt = ""
        speaker: Optional[str] = None
        if brain.transcript and brain.transcript.segments:
            matching = [
                s for s in brain.transcript.segments
                if s.start >= seg_start - 0.5 and s.end <= seg_end + 0.5
            ]
            if matching:
                excerpt = " ".join(s.text for s in matching)
                speakers = {s.speaker for s in matching if s.speaker}
                if len(speakers) == 1:
                    speaker = speakers.pop()

        if len(segments) >= config.max_segments_per_video:
            break

        segment = SemanticSegment(
            segment_id=f"{brain.video_id}_seg_{i - 1}",
            video_id=brain.video_id,
            segment_index=i - 1,
            time_range=TimeRange(start=seg_start, end=seg_end),
            segment_type=seg_type,
            boundary_types=list(set(btypes)),
            description=prev_boundary.label or "",
            confidence=prev_boundary.strength,
            signals=dict(prev_boundary.signals),
            transcript_excerpt=excerpt,
            speaker=speaker,
        )
        segments.append(segment)
        prev_boundary = curr_boundary

    # Add final segment from last boundary to end
    if boundaries_sorted and all_boundaries:
        last_time = max(b.time for b in all_boundaries)
        if duration - last_time >= config.min_segment_duration:
            last_boundary = boundaries_sorted[-1]
            btypes = last_boundary.boundary_types
            if BoundaryType.STRUCTURAL in btypes:
                seg_type = SegmentType.STRUCTURAL
            elif BoundaryType.SPEAKER in btypes:
                seg_type = SegmentType.SPEAKER
            elif BoundaryType.VISUAL in btypes:
                seg_type = SegmentType.SCENE
            else:
                seg_type = SegmentType.TOPIC

            excerpt = ""
            speaker = None
            if brain.transcript and brain.transcript.segments:
                matching = [
                    s for s in brain.transcript.segments
                    if s.start >= last_time - 0.5
                ]
                if matching:
                    excerpt = " ".join(s.text for s in matching)
                    speakers = {s.speaker for s in matching if s.speaker}
                    if len(speakers) == 1:
                        speaker = speakers.pop()

            segments.append(SemanticSegment(
                segment_id=f"{brain.video_id}_seg_{len(segments)}",
                video_id=brain.video_id,
                segment_index=len(segments),
                time_range=TimeRange(start=last_time, end=duration),
                segment_type=seg_type,
                boundary_types=list(set(btypes)),
                confidence=0.5,
                transcript_excerpt=excerpt,
                speaker=speaker,
            ))

    return segments


def _build_hierarchy(
    segments: list[SemanticSegment],
) -> list[SemanticSegment]:
    """Build a parent-child hierarchy from flat segments.

    Groups consecutive segments of the same type under a parent.
    For example, SPEAKER segments by the same speaker get a parent
    TOPIC segment.

    V1 uses a simple greedy merge: consecutive segments with the same
    segment_type and (if SPEAKER) same speaker are grouped.
    """
    if len(segments) < 2:
        return segments

    result: list[SemanticSegment] = []
    i = 0
    while i < len(segments):
        seg = segments[i]
        merged = [seg]

        # Look ahead for mergeable siblings
        j = i + 1
        while j < len(segments):
            next_seg = segments[j]
            same_type = next_seg.segment_type == seg.segment_type
            same_speaker = (
                seg.speaker is not None
                and next_seg.speaker == seg.speaker
            )
            if same_type and same_speaker:
                merged.append(next_seg)
                j += 1
            else:
                break

        if len(merged) > 1:
            parent_id = f"{merged[0].video_id}_parent_{len(result)}"
            child_ids = [m.segment_id for m in merged]

            for m in merged:
                m.parent_segment_id = parent_id
                m.child_segment_ids = []

            parent = SemanticSegment(
                segment_id=parent_id,
                video_id=merged[0].video_id,
                segment_index=len(result),
                time_range=TimeRange(start=merged[0].time_range.start, end=merged[-1].time_range.end),
                segment_type=seg.segment_type,
                child_segment_ids=child_ids,
                description=f"Group of {len(merged)} {seg.segment_type.value} segments",
                confidence=sum(m.confidence for m in merged) / len(merged),
            )
            result.append(parent)

        result.extend(merged)
        i = j

    if len(result) > len(segments):
        logger.debug("Hierarchy built: %d segments → %d (with %d parents)",
                     len(segments), len(result), len(result) - len(segments))

    return result


class SegmentIntelligenceEngine:
    """Orchestrates the segment intelligence pipeline for one video.

    Usage:
        engine = SegmentIntelligenceEngine(config=my_config)
        segment_layer = engine.segment(brain)

    The engine is stateless and reusable — call segment() for each video.
    """

    def __init__(
        self,
        config: SegmentConfig | None = None,
    ) -> None:
        self._config = config or SegmentConfig()

    def segment(self, brain: VideoBrain) -> SegmentLayer:
        """Run the full segment intelligence pipeline on a VideoBrain.

        Pipeline stages:
          1. Extract signals from available graph layers
          2. Derive signal weights from ContentProcessingProfile
          3. Fuse boundaries (group, score, classify, filter)
          4. Build segments from scored boundaries
          5. Assemble hierarchy (if enabled)
          6. Return SegmentLayer

        Never raises — missing layers produce empty segments list.
        """
        start = time_module.perf_counter()

        duration_seconds = 0.0
        if brain.metadata and brain.metadata.duration_seconds:
            duration_seconds = brain.metadata.duration_seconds

        # Stage 1: Extract signals
        all_signals = extract_all_signals(
            brain,
            pause_threshold=self._config.pause_boundary_threshold_seconds,
        )
        total_raw_signals = sum(len(v) for v in all_signals.values())

        # Stage 2: Derive signal weights
        signal_weights = _derive_signal_weights(brain)

        # Stage 3: Fuse and score boundaries
        boundaries = _fuse_boundaries(
            all_signals,
            signal_weights,
            self._config,
            duration_seconds,
        )

        # Stage 4: Build segments
        segments = _build_segments(
            boundaries,
            brain,
            self._config,
        )

        # Stage 5: Assemble hierarchy
        has_hierarchy = False
        if self._config.enable_hierarchy and len(segments) > 1:
            segments = _build_hierarchy(segments)
            has_hierarchy = any(s.parent_segment_id is not None for s in segments)

        elapsed = time_module.perf_counter() - start

        logger.info(
            "Segment video=%s signals=%d boundaries=%d segments=%d hierarchy=%s elapsed=%.4fs",
            brain.video_id,
            total_raw_signals,
            len(boundaries),
            len(segments),
            has_hierarchy,
            elapsed,
        )

        return SegmentLayer(
            schema_version=1,
            video_id=brain.video_id,
            segments=segments,
            boundaries=boundaries,
            total_segments=len(segments),
            has_hierarchy=has_hierarchy,
            signal_weights=signal_weights,
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )
