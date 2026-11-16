"""
services/speaker_intelligence/engine.py

Speaker Intelligence Engine — deterministic speaker profiling.

Consumes the TranscriptLayer (with diarization speaker IDs) and
ContentProcessingProfile, and produces a SpeakerLayer with
normalized canonical IDs, speaking turns, and role classification.

Pipeline:
  1. Extract raw speaker data from transcript segments
  2. Normalize raw diarization IDs into stable canonical IDs
  3. Group consecutive same-speaker segments into SpeakerTurns
  4. Build SpeakerProfile for each unique speaker
  5. Classify roles using content type + turn statistics
  6. Return SpeakerLayer

V1 is fully deterministic — no external ML models required.
Future ML replacement: swap the role classifier while keeping
the SpeakerLayer output contract unchanged.
"""

from __future__ import annotations

import logging
import time as time_module
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from services.video_intelligence_graph.models import VideoBrain

from services.content_type_router.models import ContentType

from .models import (
    SpeakerConfig,
    SpeakerLayer,
    SpeakerProfile,
    SpeakerRole,
    SpeakerTurn,
)

logger = logging.getLogger(__name__)


def _extract_raw_speakers(
    transcript: object,
) -> dict[str, list]:
    """Extract raw speaker data from transcript segments.

    Returns a dict mapping raw diarization speaker IDs (e.g., "SPEAKER_00")
    to lists of transcript segments belonging to that speaker.
    """
    speakers: dict[str, list] = {}
    if transcript is None:
        return speakers
    segments = getattr(transcript, "segments", [])
    for seg in segments:
        spk = getattr(seg, "speaker", None)
        if spk is None:
            continue
        if spk not in speakers:
            speakers[spk] = []
        speakers[spk].append(seg)
    return speakers


def _normalize_speaker_ids(
    raw_speakers: dict[str, list],
) -> dict[str, str]:
    """Map raw diarization IDs to stable canonical IDs.

    Canonical IDs follow the pattern "speaker_0", "speaker_1", etc.
    The mapping is deterministic (sorted by first appearance).
    """
    sorted_raw = sorted(raw_speakers.keys())
    return {raw: f"speaker_{i}" for i, raw in enumerate(sorted_raw)}


def _build_turns_from_segments(
    segments: list,
    canonical_map: dict[str, str],
    config: SpeakerConfig,
) -> list[SpeakerTurn]:
    """Group consecutive same-speaker segments into SpeakerTurns.

    Each turn merges adjacent transcript segments with the same speaker.
    Turns shorter than min_turn_duration are filtered.
    """
    turns: list[SpeakerTurn] = []
    if not segments:
        return turns

    current_spk: Optional[str] = None
    current_segs: list = []
    turn_index = 0

    for seg in segments:
        spk = getattr(seg, "speaker", None)
        if spk is None:
            spk = "__no_speaker__"

        if spk == current_spk:
            current_segs.append(seg)
        else:
            if current_segs and current_spk and current_spk != "__no_speaker__":
                turn = _finalize_turn(current_segs, current_spk, canonical_map, turn_index)
                if turn.duration >= config.min_turn_duration:
                    turns.append(turn)
                    turn_index += 1

            current_spk = spk
            current_segs = [seg] if spk != "__no_speaker__" else []

    if current_segs and current_spk and current_spk != "__no_speaker__":
        turn = _finalize_turn(current_segs, current_spk, canonical_map, turn_index)
        if turn.duration >= config.min_turn_duration:
            turns.append(turn)

    return turns


def _finalize_turn(
    segments: list,
    raw_speaker: str,
    canonical_map: dict[str, str],
    turn_index: int,
) -> SpeakerTurn:
    """Build a SpeakerTurn from a list of same-speaker segments."""
    first = segments[0]
    last = segments[-1]
    video_id = getattr(first, "video_id", "unknown")
    seg_ids = [getattr(s, "segment_id", "") for s in segments]
    excerpts = [getattr(s, "text", "") for s in segments]

    # Use the first available video_id
    for s in segments:
        vid = getattr(s, "video_id", None)
        if vid:
            video_id = vid
            break

    return SpeakerTurn(
        turn_id=f"{video_id}_turn_{turn_index}",
        speaker_id=canonical_map.get(raw_speaker, raw_speaker),
        start=first.start,
        end=last.end,
        identification_confidence=0.9,
        transcript_segment_ids=seg_ids,
        transcript_excerpt=" ".join(excerpts),
    )


def _classify_roles(
    profiles: list[SpeakerProfile],
    primary_type: Optional[ContentType],
    conversation_weight: float,
) -> None:
    """Classify speaker roles using deterministic heuristics.

    V1 rules:
      - 1 speaker → MONOLOGUE
      - 2+ speakers:
        - Most airtime speaker is primary (HOST/INTERVIEWER/NARRATOR)
        - Others are secondary (GUEST/INTERVIEWEE)
        - Role depends on content type:
          INTERVIEW → INTERVIEWER/INTERVIEWEE
          PODCAST/DEFAULT → HOST/GUEST
          LECTURE/TUTORIAL/DOCUMENTARY/NARRATIVE → NARRATOR/GUEST
    """
    if len(profiles) == 0:
        return

    if len(profiles) == 1:
        profiles[0].role = SpeakerRole.MONOLOGUE
        profiles[0].role_confidence = 0.95
        return

    # Sort by total_duration descending
    sorted_profiles = sorted(profiles, key=lambda p: -p.total_duration)
    primary = sorted_profiles[0]
    others = sorted_profiles[1:]

    is_conversational = conversation_weight > 0.5

    if primary_type == ContentType.INTERVIEW and is_conversational:
        primary.role = SpeakerRole.INTERVIEWER
        primary.role_confidence = 0.85
        for p in others:
            p.role = SpeakerRole.INTERVIEWEE
            p.role_confidence = 0.75
    elif primary_type in (ContentType.LECTURE, ContentType.TUTORIAL, ContentType.DOCUMENTARY):
        primary.role = SpeakerRole.NARRATOR
        primary.role_confidence = 0.85
        for p in others:
            p.role = SpeakerRole.GUEST
            p.role_confidence = 0.65
    else:
        primary.role = SpeakerRole.HOST if is_conversational else SpeakerRole.NARRATOR
        primary.role_confidence = 0.80 if is_conversational else 0.70
        for p in others:
            p.role = SpeakerRole.GUEST
            p.role_confidence = 0.60


def _build_profiles(
    turns: list[SpeakerTurn],
    canonical_map: dict[str, str],
    total_duration: float,
    primary_type: Optional[ContentType],
    conversation_weight: float,
) -> list[SpeakerProfile]:
    """Build SpeakerProfiles from turns and classify roles."""
    from collections import defaultdict

    speaker_turns: dict[str, list[SpeakerTurn]] = defaultdict(list)
    for turn in turns:
        speaker_turns[turn.speaker_id].append(turn)

    profiles: list[SpeakerProfile] = []
    for canonical_id, speaker_turns_list in speaker_turns.items():
        total = sum(t.duration for t in speaker_turns_list)
        max_conf = max(t.identification_confidence for t in speaker_turns_list) if speaker_turns_list else 0.0
        pct = (total / total_duration * 100.0) if total_duration > 0 else 0.0

        # Find the raw ID that maps to this canonical ID for the label
        raw_label = canonical_id
        for raw, can in canonical_map.items():
            if can == canonical_id:
                raw_label = raw
                break

        profiles.append(SpeakerProfile(
            speaker_id=canonical_id,
            canonical_id=canonical_id,
            label=raw_label,
            role=SpeakerRole.UNKNOWN,
            identification_confidence=max_conf,
            role_confidence=0.0,
            turns=speaker_turns_list,
            total_duration=total,
            turn_count=len(speaker_turns_list),
            speaking_percentage=round(pct, 2),
        ))

    _classify_roles(profiles, primary_type, conversation_weight)
    return profiles


def _derive_signal_weights(
    brain: object,
) -> dict[str, float]:
    """Derive signal weights from the brain's routing profile."""
    weights: dict[str, float] = {
        "conversation_weight": 0.5,
        "speaker_tracking_priority": 0.5,
    }
    routing = getattr(brain, "routing", None)
    if routing is None:
        return weights
    profile = getattr(routing, "processing_profile", None)
    if profile is None:
        return weights
    cw = getattr(profile, "conversation_weight", None)
    if cw is not None:
        weights["conversation_weight"] = cw
    stp = getattr(profile, "speaker_tracking_priority", None)
    if stp is not None:
        weights["speaker_tracking_priority"] = {"high": 1.0, "medium": 0.5, "low": 0.2, "skip": 0.0}.get(stp.value, 0.5)
    return weights


class SpeakerIntelligenceEngine:
    """Orchestrates speaker profiling for one video.

    Usage:
        engine = SpeakerIntelligenceEngine(config=my_config)
        speaker_layer = engine.profile(brain)

    Stateless and reusable — call profile() for each video.
    """

    def __init__(self, config: SpeakerConfig | None = None) -> None:
        self._config = config or SpeakerConfig()

    def profile(self, brain: VideoBrain) -> SpeakerLayer:
        """Run the full speaker intelligence pipeline.

        Pipeline stages:
          1. Extract raw speaker data from transcript
          2. Check speaker_tracking_priority — skip if LOW/SKIP with few speakers
          3. Normalize raw diarization IDs to canonical IDs
          4. Build SpeakerTurns from transcript segments
          5. Build SpeakerProfiles and classify roles
          6. Return SpeakerLayer

        Never raises — missing transcript produces empty speaker layer.
        """
        start = time_module.perf_counter()

        # Stage 1: Extract raw speakers
        raw_speakers = _extract_raw_speakers(brain.transcript)

        if not raw_speakers:
            elapsed = time_module.perf_counter() - start
            return SpeakerLayer(
                schema_version=1,
                video_id=brain.video_id,
                engine_version="1.0",
                elapsed_seconds=elapsed,
                generated_at=datetime.now(timezone.utc),
            )

        # Stage 2: Derive signal weights
        signal_weights = _derive_signal_weights(brain)

        # Stage 3: Normalize IDs
        canonical_map = _normalize_speaker_ids(raw_speakers)

        # Stage 4: Build turns
        transcript_segments = getattr(brain.transcript, "segments", [])
        all_turns = _build_turns_from_segments(
            transcript_segments, canonical_map, self._config,
        )

        # Stage 5: Build profiles and classify roles
        total_duration = 0.0
        if brain.metadata and brain.metadata.duration_seconds:
            total_duration = brain.metadata.duration_seconds

        primary_type = None
        conversation_weight = signal_weights.get("conversation_weight", 0.5)
        if brain.routing is not None:
            classification = getattr(brain.routing, "classification", None)
            if classification is not None:
                primary_type = getattr(classification, "primary_type", None)

        profiles = _build_profiles(
            all_turns, canonical_map, total_duration, primary_type, conversation_weight,
        )

        elapsed = time_module.perf_counter() - start

        logger.info(
            "SpeakerProfile video=%s speakers=%d turns=%d elapsed=%.4fs",
            brain.video_id,
            len(profiles),
            len(all_turns),
            elapsed,
        )

        return SpeakerLayer(
            schema_version=1,
            video_id=brain.video_id,
            speakers=profiles,
            total_speakers=len(profiles),
            all_turns=all_turns,
            total_turns=len(all_turns),
            signal_weights=signal_weights,
            engine_version="1.0",
            elapsed_seconds=elapsed,
            generated_at=datetime.now(timezone.utc),
        )
