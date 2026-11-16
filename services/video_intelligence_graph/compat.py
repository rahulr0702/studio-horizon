"""
services/video_intelligence_graph/compat.py

Backward-compatibility adapter between V2 ClipCandidateV2 and the V1
ClipCandidate contract used by the rendering engine and downstream modules.

Design:
  - ``to_v1_compatible(v2_candidate)`` produces a dict shaped like the V1
    ClipCandidate model_dump() output.
  - ``from_v1_dict(data)`` constructs a ClipCandidateV2 from a V1 dict,
    filling V2-only fields with sensible defaults.
  - All conversions are lossless for V1 consumers; V2-only fields are
    dropped when converting to V1 shape.
"""

from __future__ import annotations

from typing import Any

from .models import ClipCandidateV2


def to_v1_compatible(candidate: ClipCandidateV2) -> dict[str, Any]:
    """
    Convert a V2 ClipCandidateV2 to a V1-compatible dict.

    Fields present in V1 but not in V2 are populated from available V2 data:
      - engagement_score maps directly.
      - ranking_metadata is built from the ``signals`` dict.
      - reasons, segment_indices, transcript_excerpt map directly.

    V2-only fields (confidence, reasoning_trace, critique, platform_fit,
    human_review) are omitted from the output.
    """
    return {
        "clip_id": candidate.clip_id,
        "video_id": candidate.video_id,
        "start_time": candidate.start_time,
        "end_time": candidate.end_time,
        "transcript_excerpt": candidate.transcript_excerpt,
        "engagement_score": candidate.engagement_score,
        "reasons": list(candidate.reasons),
        "rank": candidate.rank,
        "segment_indices": list(candidate.segment_indices),
        "ranking_metadata": dict(candidate.signals),
    }


def from_v1_dict(data: dict[str, Any]) -> ClipCandidateV2:
    """
    Construct a ClipCandidateV2 from a V1 clip dict.

    V2-only fields that don't exist in V1 are set to defaults:
      - confidence = engagement_score (best-effort mapping)
      - signals = ranking_metadata or empty dict
      - reasoning_trace = None
      - critique = None
      - platform_fit = {}
      - human_review = None
    """
    return ClipCandidateV2(
        clip_id=data.get("clip_id", ""),
        video_id=data.get("video_id", ""),
        start_time=data.get("start_time", 0.0),
        end_time=data.get("end_time", 0.0),
        transcript_excerpt=data.get("transcript_excerpt", ""),
        engagement_score=data.get("engagement_score", 0.0),
        confidence=data.get("engagement_score", 0.0),
        reasons=data.get("reasons", []),
        rank=data.get("rank", 0),
        segment_indices=data.get("segment_indices", []),
        signals=data.get("ranking_metadata", {}),
        reasoning_trace=None,
        critique=None,
        platform_fit={},
        human_review=None,
    )
