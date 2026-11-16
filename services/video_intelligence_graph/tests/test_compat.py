"""
tests/test_compat.py

Unit tests for the V1/V2 compatibility adapter.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from services.video_intelligence_graph.compat import from_v1_dict, to_v1_compatible
from services.video_intelligence_graph.models import ClipCandidateV2


class TestCompat:

    def test_to_v1_compatible_drops_v2_only_fields(self):
        v2 = ClipCandidateV2(
            clip_id="c1",
            video_id="v1",
            start_time=0.0,
            end_time=10.0,
            engagement_score=0.85,
            confidence=0.90,
            reasons=["hook", "energy"],
            signals={"energy": 0.7},
            reasoning_trace="high energy",
            critique="trim start",
            platform_fit={"tiktok": 0.9},
            human_review={"reviewed": True},
        )
        v1 = to_v1_compatible(v2)
        assert v1["clip_id"] == "c1"
        assert v1["engagement_score"] == 0.85
        assert v1["ranking_metadata"] == {"energy": 0.7}
        assert "confidence" not in v1
        assert "reasoning_trace" not in v1
        assert "critique" not in v1
        assert "platform_fit" not in v1
        assert "human_review" not in v1

    def test_from_v1_dict_populates_defaults(self):
        v1_data = {
            "clip_id": "c1",
            "video_id": "v1",
            "start_time": 0.0,
            "end_time": 10.0,
            "transcript_excerpt": "hello world",
            "engagement_score": 0.85,
            "reasons": ["hook"],
            "rank": 1,
            "segment_indices": [0, 1],
            "ranking_metadata": {"energy": 0.7},
        }
        v2 = from_v1_dict(v1_data)
        assert v2.clip_id == "c1"
        assert v2.engagement_score == 0.85
        assert v2.confidence == 0.85  # mapped from engagement_score
        assert v2.signals == {"energy": 0.7}
        assert v2.reasoning_trace is None
        assert v2.critique is None
        assert v2.platform_fit == {}
        assert v2.human_review is None

    def test_nested_ranking_metadata_is_not_a_valid_signal_store(self):
        """A decision trace must not be nested inside ranking_metadata.

        ``from_v1_dict`` treats ranking_metadata as the numeric
        ``ClipCandidateV2.signals`` mapping. A nested object would break
        V1-to-V2 conversion, which is why the traceability plan uses a
        separate graph layer instead.
        """
        v1_data = {
            "clip_id": "c1",
            "video_id": "v1",
            "ranking_metadata": {
                "energy": 0.7,
                "decision_trace": {"selected": True},
            },
        }
        with pytest.raises(ValidationError):
            from_v1_dict(v1_data)

    def test_round_trip_preserves_v1_fields(self):
        v2 = ClipCandidateV2(
            clip_id="c1",
            video_id="v1",
            start_time=0.0,
            end_time=10.0,
            engagement_score=0.85,
            confidence=0.90,
            reasons=["hook"],
        )
        v1_dict = to_v1_compatible(v2)
        restored = from_v1_dict(v1_dict)
        # V2-only fields get defaults from_v1, but core V1 fields match
        assert restored.clip_id == v2.clip_id
        assert restored.start_time == v2.start_time
        assert restored.end_time == v2.end_time
        assert restored.engagement_score == v2.engagement_score
        assert restored.reasons == v2.reasons
