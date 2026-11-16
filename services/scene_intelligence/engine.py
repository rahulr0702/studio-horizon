"""
services/scene_intelligence/engine.py

Scene Intelligence Engine — deterministic scene classification.

Answers the question "what visual environment exists during each
semantic segment?" using content profile heuristics, existing scene
cut metadata, and segment properties.

Pipeline:
  1. Collect input segments from SegmentLayer and StructureLayer
  2. Determine probable scene types from ContentProcessingProfile
  3. Classify each segment using position, content type, speaker count,
     and transition density heuristics
  4. Build SceneProfile aggregates
  5. Return SceneLayer

V1 is fully deterministic — no computer vision models required.
Future ML replacement: swap the classifier while keeping the
SceneLayer output contract unchanged.
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.content_type_router.models import ContentType
from services.video_intelligence_graph.models import TimeRange

from .models import (
    SceneConfig,
    SceneLayer,
    SceneProfile,
    SceneSegment,
    SceneTransition,
    SceneType,
)

logger = logging.getLogger(__name__)

# ── Content type → likely scene types (descending probability) ───────

CONTENT_SCENE_MAP: dict[ContentType, list[SceneType]] = {
    ContentType.PODCAST: [SceneType.TALKING_HEAD, SceneType.B_ROLL, SceneType.TRANSITION],
    ContentType.INTERVIEW: [SceneType.INTERVIEW, SceneType.TALKING_HEAD, SceneType.B_ROLL],
    ContentType.LECTURE: [SceneType.PRESENTATION, SceneType.SLIDES, SceneType.TALKING_HEAD, SceneType.WHITEBOARD],
    ContentType.TUTORIAL: [SceneType.SCREEN_RECORDING, SceneType.CODE_EDITOR, SceneType.PRESENTATION, SceneType.TALKING_HEAD, SceneType.PRODUCT_DEMO],
    ContentType.PRESENTATION: [SceneType.PRESENTATION, SceneType.SLIDES, SceneType.TALKING_HEAD],
    ContentType.CODING: [SceneType.CODE_EDITOR, SceneType.SCREEN_RECORDING, SceneType.TALKING_HEAD],
    ContentType.GAMING: [SceneType.GAMEPLAY, SceneType.REACTION, SceneType.PICTURE_IN_PICTURE, SceneType.TALKING_HEAD],
    ContentType.SPORTS: [SceneType.DOCUMENTARY_FOOTAGE, SceneType.OUTDOOR, SceneType.MULTI_CAMERA],
    ContentType.NEWS: [SceneType.TALKING_HEAD, SceneType.DOCUMENTARY_FOOTAGE, SceneType.INDOOR, SceneType.B_ROLL],
    ContentType.COMMENTARY: [SceneType.TALKING_HEAD, SceneType.GAMEPLAY, SceneType.B_ROLL, SceneType.REACTION],
    ContentType.REACTION: [SceneType.REACTION, SceneType.PICTURE_IN_PICTURE, SceneType.TALKING_HEAD],
    ContentType.ENTERTAINMENT: [SceneType.TALKING_HEAD, SceneType.OUTDOOR, SceneType.INDOOR, SceneType.TRANSITION],
    ContentType.EDUCATIONAL: [SceneType.PRESENTATION, SceneType.ANIMATION, SceneType.WHITEBOARD, SceneType.TALKING_HEAD],
    ContentType.EXPLAINER: [SceneType.ANIMATION, SceneType.WHITEBOARD, SceneType.PRESENTATION, SceneType.TALKING_HEAD],
    ContentType.VLOG: [SceneType.TALKING_HEAD, SceneType.OUTDOOR, SceneType.INDOOR, SceneType.TRANSITION],
    ContentType.DOCUMENTARY: [SceneType.DOCUMENTARY_FOOTAGE, SceneType.OUTDOOR, SceneType.INDOOR, SceneType.B_ROLL, SceneType.TALKING_HEAD],
}

# Default for any unmapped content type
DEFAULT_SCENE_TYPES: list[SceneType] = [
    SceneType.TALKING_HEAD, SceneType.INDOOR, SceneType.TRANSITION, SceneType.UNKNOWN,
]

# ── Visual complexity by scene type ─────────────────────────────────

SCENE_COMPLEXITY_MAP: dict[SceneType, float] = {
    SceneType.TALKING_HEAD: 0.25,
    SceneType.INTERVIEW: 0.55,
    SceneType.ZOOM_CALL: 0.50,
    SceneType.PRESENTATION: 0.50,
    SceneType.SLIDES: 0.20,
    SceneType.SCREEN_RECORDING: 0.30,
    SceneType.CODE_EDITOR: 0.20,
    SceneType.GAMEPLAY: 0.85,
    SceneType.PRODUCT_DEMO: 0.55,
    SceneType.WHITEBOARD: 0.30,
    SceneType.ANIMATION: 0.70,
    SceneType.DOCUMENTARY_FOOTAGE: 0.80,
    SceneType.OUTDOOR: 0.85,
    SceneType.INDOOR: 0.50,
    SceneType.B_ROLL: 0.65,
    SceneType.REACTION: 0.60,
    SceneType.SPLIT_SCREEN: 0.60,
    SceneType.MULTI_CAMERA: 0.80,
    SceneType.PICTURE_IN_PICTURE: 0.65,
    SceneType.TITLE_CARD: 0.15,
    SceneType.TRANSITION: 0.40,
    SceneType.UNKNOWN: 0.50,
}


def _get_scene_types_for_content(
    primary_type: Optional[ContentType],
) -> list[SceneType]:
    """Return likely scene types for a given content type, ordered by
    descending probability."""
    if primary_type and primary_type in CONTENT_SCENE_MAP:
        return CONTENT_SCENE_MAP[primary_type]
    return DEFAULT_SCENE_TYPES


def _compute_transition_density(
    scene_cuts: list,
    duration: float,
) -> float:
    """Compute scene cut density (cuts per 10 seconds)."""
    if duration <= 0:
        return 0.0
    return len(scene_cuts) / duration * 10.0


def _classify_scene_type(
    segment_index: int,
    total_segments: int,
    segment_duration: float,
    speaker_count: int,
    transition_density: float,
    scene_types_for_content: list[SceneType],
    has_structure_segment: bool,
) -> tuple[SceneType, float]:
    """Classify a single segment's scene type using V1 heuristics.

    Returns (SceneType, confidence).
    """
    position_ratio = segment_index / max(total_segments, 1)
    is_short = segment_duration < 3.0
    is_opening = position_ratio < 0.05
    is_closing = position_ratio > 0.95
    has_high_density = transition_density > 1.0
    has_no_speakers = speaker_count == 0
    has_multiple_speakers = speaker_count >= 2

    # Short segments are likely transitions or b-roll
    if is_short and has_high_density:
        return SceneType.TRANSITION, 0.65

    if is_short and has_no_speakers:
        return SceneType.B_ROLL, 0.55

    # Opening segment
    if is_opening:
        if has_no_speakers:
            return SceneType.TITLE_CARD, 0.50
        if scene_types_for_content:
            return scene_types_for_content[0], 0.45
        return SceneType.TALKING_HEAD, 0.40

    # Closing segment
    if is_closing:
        return SceneType.TALKING_HEAD, 0.45

    # High transition density → b-roll or montage
    if has_high_density and has_no_speakers:
        return SceneType.B_ROLL, 0.50

    # Multiple speakers → interview or split-screen
    if has_multiple_speakers:
        if SceneType.INTERVIEW in scene_types_for_content[:3]:
            return SceneType.INTERVIEW, 0.60
        if SceneType.ZOOM_CALL in scene_types_for_content:
            return SceneType.ZOOM_CALL, 0.55
        return SceneType.SPLIT_SCREEN, 0.40

    # No speakers → content-type dependent
    if has_no_speakers:
        for st in scene_types_for_content:
            if st in (SceneType.SLIDES, SceneType.SCREEN_RECORDING,
                      SceneType.CODE_EDITOR, SceneType.GAMEPLAY,
                      SceneType.DOCUMENTARY_FOOTAGE, SceneType.OUTDOOR,
                      SceneType.ANIMATION, SceneType.PRODUCT_DEMO,
                      SceneType.WHITEBOARD):
                return st, 0.50
        return SceneType.UNKNOWN, 0.35

    # Default: first likely scene type
    if scene_types_for_content:
        return scene_types_for_content[0], 0.45

    return SceneType.UNKNOWN, 0.30


def _collect_segments(
    brain: VideoBrain,
) -> list:
    """Collect segments to classify from the brain.

    Prefers SemanticSegments from SegmentLayer (which have hierarchy,
    speaker, and topic context). Falls back to StructureLayer segments.
    Returns empty list if neither is available.
    """
    seg_layer = getattr(brain, "segments", None)
    if seg_layer is not None:
        segs = getattr(seg_layer, "segments", [])
        if segs:
            return segs

    struct_layer = getattr(brain, "structure", None)
    if struct_layer is not None:
        return getattr(struct_layer, "segments", [])

    return []


def _count_speakers_in_segment(
    segment: object,
    brain: VideoBrain,
) -> int:
    """Count unique speakers active during a segment's time range.

    Uses SpeakerLayer (if available) for authoritative speaker data.
    Falls back to transcript segment speakers.
    """
    start = getattr(segment, "start", None)
    end = getattr(segment, "end", None)
    time_range = getattr(segment, "time_range", None)
    if time_range is not None:
        start = time_range.start
        end = time_range.end
    if start is None or end is None:
        return 0

    # Prefer SpeakerLayer
    speakers = getattr(brain, "speakers", None)
    if speakers is not None:
        speaker_list = getattr(speakers, "speakers", [])
        active = set()
        for sp in speaker_list:
            for turn in getattr(sp, "turns", []):
                t_start = getattr(turn, "start", 0)
                t_end = getattr(turn, "end", 0)
                if t_start < end and t_end > start:
                    active.add(sp.speaker_id)
        return len(active)

    # Fallback: transcript segment speaker field
    transcript = getattr(brain, "transcript", None)
    if transcript is not None:
        t_segs = getattr(transcript, "segments", [])
        active = set()
        for ts in t_segs:
            spk = getattr(ts, "speaker", None)
            ts_start = getattr(ts, "start", 0)
            ts_end = getattr(ts, "end", 0)
            if spk and ts_start < end and ts_end > start:
                active.add(spk)
        return len(active)

    return 0


def _get_referenced_ids(
    segment: object,
    brain: VideoBrain,
    start: float,
    end: float,
) -> tuple[list[str], list[str], list[str]]:
    """Collect segment_ids, topic_ids, and speaker_ids overlapping the
    segment's time range using existing intelligence layers.

    Prefers references over duplication.
    """
    seg_ids: list[str] = []
    topic_ids: list[str] = []
    speaker_ids: list[str] = []

    # Segment IDs from SegmentLayer
    seg_layer = getattr(brain, "segments", None)
    if seg_layer is not None:
        for s in getattr(seg_layer, "segments", []):
            tr = getattr(s, "time_range", None)
            if tr and tr.start < end and tr.end > start:
                seg_ids.append(getattr(s, "segment_id", ""))

    # Topic IDs from TopicLayer
    topic_layer = getattr(brain, "topics", None)
    if topic_layer is not None:
        for t in getattr(topic_layer, "topics", []):
            tr = getattr(t, "time_range", None)
            if tr and tr.start < end and tr.end > start:
                topic_ids.append(getattr(t, "topic_id", ""))

    # Speaker IDs from SpeakerLayer
    speaker_layer = getattr(brain, "speakers", None)
    if speaker_layer is not None:
        for sp in getattr(speaker_layer, "speakers", []):
            for turn in getattr(sp, "turns", []):
                t_start = getattr(turn, "start", 0)
                t_end = getattr(turn, "end", 0)
                if t_start < end and t_end > start:
                    sid = getattr(sp, "speaker_id", None)
                    if sid and sid not in speaker_ids:
                        speaker_ids.append(sid)

    return seg_ids, topic_ids, speaker_ids


def _collect_transitions(
    structure_layer: object,
    start: float,
    end: float,
) -> list[SceneTransition]:
    """Collect SceneTransitions from StructureLayer within time range."""
    transitions: list[SceneTransition] = []
    if structure_layer is None:
        return transitions
    for seg in getattr(structure_layer, "segments", []):
        for cut in getattr(seg, "scene_cuts", []):
            t = getattr(cut, "time", -1)
            if start <= t <= end:
                transitions.append(SceneTransition(
                    time=t,
                    transition_type=getattr(cut, "cut_type", "cut"),
                    strength=0.8 if getattr(cut, "cut_type", "") == "hard" else 0.5,
                    confidence=getattr(cut, "confidence", 0.5),
                ))
    return transitions


def _build_profiles(
    scenes: list[SceneSegment],
) -> list[SceneProfile]:
    """Aggregate SceneSegment statistics into SceneProfiles by type."""
    from collections import defaultdict

    by_type: dict[SceneType, dict] = defaultdict(lambda: {
        "count": 0, "total_duration": 0.0, "confidence_sum": 0.0, "scene_ids": [],
    })
    for sc in scenes:
        info = by_type[sc.scene_type]
        info["count"] += 1
        info["total_duration"] += sc.duration
        info["confidence_sum"] += sc.confidence
        info["scene_ids"].append(sc.scene_id)

    profiles: list[SceneProfile] = []
    for scene_type, info in by_type.items():
        avg_conf = info["confidence_sum"] / max(info["count"], 1)
        profiles.append(SceneProfile(
            scene_type=scene_type,
            count=info["count"],
            total_duration=round(info["total_duration"], 3),
            average_confidence=round(avg_conf, 4),
            scene_ids=info["scene_ids"],
        ))

    profiles.sort(key=lambda p: -p.total_duration)
    return profiles


class SceneIntelligenceEngine:
    """Orchestrates scene classification for one video.

    Usage:
        engine = SceneIntelligenceEngine(config=my_config)
        scene_layer = engine.classify(brain)

    Stateless and reusable — call classify() for each video.
    """

    def __init__(self, config: SceneConfig | None = None) -> None:
        self._config = config or SceneConfig()

    def classify(self, brain: VideoBrain) -> SceneLayer:
        """Run the full scene intelligence pipeline.

        Pipeline stages:
          1. Collect segments from SegmentLayer / StructureLayer
          2. Determine scene types from ContentProcessingProfile
          3. For each segment, classify scene type using heuristics
          4. Collect transitions from StructureLayer
          5. Build SceneProfiles
          6. Return SceneLayer

        Never raises — missing layers produce empty scene layer.
        """
        start_time = time_module.perf_counter()

        # Stage 1: Collect segments
        segments = _collect_segments(brain)

        if not segments:
            elapsed = time_module.perf_counter() - start_time
            return SceneLayer(
                schema_version=1,
                video_id=brain.video_id,
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 2: Derive signal weights & scene types
        primary_type = None
        visual_weight = 0.5
        scene_weight = 0.5
        if brain.routing is not None:
            classification = getattr(brain.routing, "classification", None)
            if classification is not None:
                primary_type = getattr(classification, "primary_type", None)
            profile = getattr(brain.routing, "processing_profile", None)
            if profile is not None:
                visual_weight = getattr(profile, "visual_weight", 0.5)
                scene_weight = getattr(profile, "scene_weight", 0.5)

        scene_types_for_content = _get_scene_types_for_content(primary_type)
        scene_cuts = _collect_all_cuts(brain)

        # Stage 3: Compute total duration and transition density
        total_duration = 0.0
        if brain.metadata and brain.metadata.duration_seconds:
            total_duration = brain.metadata.duration_seconds
        else:
            last_seg = segments[-1]
            if hasattr(last_seg, "time_range") and last_seg.time_range:
                total_duration = last_seg.time_range.end
            elif hasattr(last_seg, "end"):
                total_duration = last_seg.end

        transition_density = _compute_transition_density(scene_cuts, total_duration)

        # Stage 4: Classify each segment
        structure_layer = getattr(brain, "structure", None)
        scenes: list[SceneSegment] = []
        total_segments = len(segments)

        for i, seg in enumerate(segments):
            seg_start, seg_end = _get_segment_times(seg)
            if seg_end - seg_start < self._config.min_scene_duration:
                continue

            speaker_count = _count_speakers_in_segment(seg, brain)

            scene_type, confidence = _classify_scene_type(
                segment_index=i,
                total_segments=total_segments,
                segment_duration=seg_end - seg_start,
                speaker_count=speaker_count,
                transition_density=transition_density,
                scene_types_for_content=scene_types_for_content,
                has_structure_segment=structure_layer is not None,
            )

            seg_ids, topic_ids, speaker_ids = _get_referenced_ids(
                seg, brain, seg_start, seg_end,
            )

            transitions = _collect_transitions(
                structure_layer, seg_start, seg_end,
            )

            visual_complexity = SCENE_COMPLEXITY_MAP.get(scene_type, 0.5)
            dominant = scene_type.value.replace("_", " ").title()

            scenes.append(SceneSegment(
                scene_id=f"{brain.video_id}_scene_{i}",
                video_id=brain.video_id,
                scene_index=i,
                scene_type=scene_type,
                start=seg_start,
                end=seg_end,
                confidence=round(confidence * scene_weight, 4),
                dominant_visual_context=dominant,
                visual_complexity=visual_complexity,
                detected_transitions=transitions,
                segment_ids=seg_ids,
                topic_ids=topic_ids,
                speaker_ids=speaker_ids,
                metadata={
                    "content_type": primary_type.value if primary_type else "unknown",
                    "speaker_count": speaker_count,
                    "transition_density": round(transition_density, 4),
                },
            ))

            if len(scenes) >= self._config.max_scenes:
                break

        # Stage 5: Build profiles
        profiles = _build_profiles(scenes)
        has_changes = len(scenes) > 1 and any(
            scenes[i].scene_type != scenes[i - 1].scene_type
            for i in range(1, len(scenes))
        )

        elapsed = time_module.perf_counter() - start_time

        logger.info(
            "SceneClassify video=%s content_type=%s segments=%d scenes=%d profiles=%d changes=%s elapsed=%.4fs",
            brain.video_id,
            primary_type.value if primary_type else "unknown",
            len(segments),
            len(scenes),
            len(profiles),
            has_changes,
            elapsed,
        )

        return SceneLayer(
            schema_version=1,
            video_id=brain.video_id,
            scenes=scenes,
            timeline=sorted(scenes, key=lambda s: s.start),
            profiles=profiles,
            total_scenes=len(scenes),
            has_scene_changes=has_changes,
            signal_weights={
                "visual_weight": visual_weight,
                "scene_weight": scene_weight,
                "transition_density": round(transition_density, 4),
            },
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )


# ── Internal helpers ────────────────────────────────────────────────

def _get_segment_times(seg: object) -> tuple[float, float]:
    """Extract start and end times from a segment (SemanticSegment or
    SegmentStructure)."""
    tr = getattr(seg, "time_range", None)
    if tr is not None:
        return tr.start, tr.end
    start = getattr(seg, "start", 0.0)
    end = getattr(seg, "end", 0.0)
    return start, end


def _collect_all_cuts(brain: VideoBrain) -> list:
    """Collect all SceneCut objects from the StructureLayer."""
    structure = getattr(brain, "structure", None)
    if structure is None:
        return []
    cuts: list = []
    for seg in getattr(structure, "segments", []):
        cuts.extend(getattr(seg, "scene_cuts", []))
    return cuts
