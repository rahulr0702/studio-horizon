"""Deterministic tests for speech-aware boundary refinement.

These tests use synthetic transcript timings only. They do not require media,
FFmpeg, a database, or a network connection.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from services.boundary_refinement.engine import BoundaryRefinementEngine
from services.boundary_refinement.models import RefinementConfig
from services.boundary_refinement.speech import build_speech_boundary_index
from services.candidate_generation.models import (
    CandidateClip,
    CandidateGenerationLayer,
    GenerationProfile,
)
from services.portfolio_selection.models import (
    PortfolioProfile,
    PortfolioSelectionLayer,
    SelectedCandidate,
    SelectionEvidence,
)
from services.video_intelligence_graph.models import (
    GraphMetadata,
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
    VideoBrain,
)


def _brain(
    transcript: TranscriptLayer | None,
    *,
    duration: float = 60.0,
    video_id: str = "v1",
) -> VideoBrain:
    return VideoBrain(
        video_id=video_id,
        metadata=GraphMetadata(
            video_id=video_id,
            duration_seconds=duration,
        ),
        transcript=transcript,
    )


def _transcript(
    *,
    words: list[tuple[str, float, float]] | None = None,
    segment_text: str = "",
    segment_start: float = 0.0,
    segment_end: float = 0.0,
) -> TranscriptLayer:
    word_models = [
        TranscriptWord(word=text, start=start, end=end, confidence=0.9)
        for text, start, end in (words or [])
    ]
    return TranscriptLayer(
        segments=[
            TranscriptSegment(
                text=segment_text,
                start=segment_start,
                end=segment_end,
                words=word_models,
                confidence=0.9,
            )
        ]
    )


def _refine(
    brain: VideoBrain,
    *,
    start: float,
    end: float,
    config: RefinementConfig,
):
    candidate = CandidateClip(
        candidate_id="c1",
        video_id=brain.video_id,
        start_time=start,
        end_time=end,
    )
    cg = CandidateGenerationLayer(
        video_id=brain.video_id,
        candidates=[candidate],
        total_candidates=1,
        profile=GenerationProfile(
            video_id=brain.video_id, total_candidates=1
        ),
    )
    selected = SelectedCandidate(
        candidate_id="c1",
        video_id=brain.video_id,
        selection_order=1,
        rank=1,
        composite_score=0.85,
        metadata={"start_time": start, "end_time": end},
        evidence=SelectionEvidence(ranking_position=1, ranking_score=0.85),
    )
    portfolio = PortfolioSelectionLayer(
        video_id=brain.video_id,
        selected_candidates=[selected],
        profile=PortfolioProfile(video_id=brain.video_id, total_selected=1),
    )
    layer = BoundaryRefinementEngine(config).refine(
        brain, portfolio_layer=portfolio, cg_layer=cg
    )
    assert len(layer.refined_clips) == 1
    return layer.refined_clips[0]


def test_mid_word_end_is_repaired_to_word_edge():
    brain = _brain(
        _transcript(
            words=[
                ("This", 10.0, 10.3),
                ("is", 10.3, 10.6),
                ("a", 10.6, 10.8),
                ("complete", 10.8, 11.2),
                ("sentence", 11.2, 11.6),
                ("that", 11.6, 11.9),
                ("continues.", 11.9, 12.5),
            ],
            segment_text="This is a complete sentence that continues.",
            segment_start=10.0,
            segment_end=12.5,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=11.4,
        config=RefinementConfig(
            max_start_extension=3.0,
            max_end_extension=0.4,
            max_sentence_extension=0.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 11.6
    assert speech["end"]["decision"] == "word_cut_repair"
    assert speech["end"]["word_cut_repaired"] is True
    assert speech["end"]["mid_sentence_unresolved"] is True
    assert "still cuts a word" not in " ".join(speech["warnings"])


def test_mid_sentence_start_completes_current_sentence():
    brain = _brain(
        _transcript(
            words=[
                ("A", 10.0, 10.2),
                ("complete", 10.2, 11.0),
                ("sentence.", 11.0, 14.0),
                ("Next", 15.0, 15.4),
                ("sentence.", 15.4, 20.0),
            ],
            segment_text="A complete sentence. Next sentence.",
            segment_start=10.0,
            segment_end=20.0,
        )
    )
    rc = _refine(
        brain,
        start=12.5,
        end=20.0,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=4.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 20.0
    assert speech["start"]["decision"] == "sentence_start"
    assert speech["start"]["sentence_completed"] is True
    assert speech["start"]["containing_sentence"]["text"].startswith("A complete")


def test_natural_sentence_boundaries_are_preserved():
    brain = _brain(
        _transcript(
            words=[
                ("A", 10.0, 10.2),
                ("complete", 10.2, 11.0),
                ("sentence.", 11.0, 14.0),
            ],
            segment_text="A complete sentence.",
            segment_start=10.0,
            segment_end=14.0,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=14.0,
        config=RefinementConfig(
            max_start_extension=3.0,
            max_end_extension=3.0,
            max_sentence_extension=8.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 14.0
    assert speech["start"]["natural_boundary_at_original"] == "sentence"
    assert speech["end"]["natural_boundary_at_original"] == "sentence"
    assert speech["start"]["decision"] == "unchanged"
    assert speech["end"]["decision"] == "unchanged"


def test_short_highlight_can_complete_sentence_within_cap():
    brain = _brain(
        _transcript(
            words=[
                ("Short", 10.0, 10.4),
                ("highlight", 10.4, 11.0),
                ("finishes", 11.0, 12.0),
                ("here.", 12.0, 16.0),
            ],
            segment_text="Short highlight finishes here.",
            segment_start=10.0,
            segment_end=16.0,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=15.0,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=2.0,
            min_clip_duration=5.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 16.0
    assert rc.refined_duration == 6.0
    assert speech["end"]["sentence_completed"] is True


def test_missing_word_timings_use_segment_fallback_without_fabrication():
    brain = _brain(
        _transcript(
            words=[],
            segment_text="A complete sentence.",
            segment_start=10.0,
            segment_end=12.0,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=11.2,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.3,
            max_sentence_extension=2.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_end == 12.0
    assert speech["word_timings_available"] is False
    assert speech["word_timing_source"] == "segment_fallback"
    assert speech["end"]["sentence_completed"] is True
    assert any("No valid word timings" in item for item in speech["warnings"])


def test_max_clip_duration_prevents_sentence_completion():
    brain = _brain(
        _transcript(
            words=[
                ("A", 10.0, 10.2),
                ("long", 10.2, 11.0),
                ("sentence", 11.0, 19.5),
                ("continues.", 19.5, 25.0),
            ],
            segment_text="A long sentence continues.",
            segment_start=10.0,
            segment_end=25.0,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=19.5,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=10.0,
            min_clip_duration=5.0,
            max_clip_duration=10.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_duration <= 10.0
    assert speech["end"]["sentence_completed"] is False
    assert speech["end"]["mid_sentence_unresolved"] is True
    assert any("max_sentence_extension" in item for item in speech["warnings"])


def test_media_end_is_respected_even_when_sentence_continues():
    brain = _brain(
        _transcript(
            words=[],
            segment_text="The sentence continues past the media.",
            segment_start=10.0,
            segment_end=15.0,
        ),
        duration=12.0,
    )
    rc = _refine(
        brain,
        start=10.0,
        end=11.0,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=8.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    assert rc.refined_end <= 12.0
    assert rc.metadata["speech_boundary"]["word_timing_source"] == (
        "segment_fallback"
    )


def test_invalid_and_out_of_bounds_word_timings_are_skipped_and_reported():
    transcript = SimpleNamespace(
        segments=[
            SimpleNamespace(
                text="Mixed timings.",
                start=10.0,
                end=12.0,
                confidence=0.9,
                words=[
                    SimpleNamespace(word="good", start=10.0, end=10.5),
                    SimpleNamespace(word="negative", start=-1.0, end=0.5),
                    SimpleNamespace(word="backwards", start=11.0, end=10.5),
                    SimpleNamespace(word="nan", start=math.nan, end=11.5),
                    SimpleNamespace(word="past-media", start=12.5, end=13.0),
                    SimpleNamespace(word="clamped", start=11.8, end=13.0),
                ],
            )
        ]
    )
    brain = _brain(None, duration=12.0)
    brain.transcript = transcript  # type: ignore[assignment]
    index = build_speech_boundary_index(brain)
    assert [word.text for word in index.words] == ["good", "clamped"]
    assert index.words[1].end == 12.0
    assert index.word_timings_available is True
    assert any("Skipped 4" in item for item in index.warnings)
    assert any("Clamped 1" in item for item in index.warnings)


def test_natural_sentence_end_is_not_extended_into_next_sentence():
    brain = _brain(
        _transcript(
            words=[
                ("A", 10.0, 10.2),
                ("great", 10.2, 10.8),
                ("punchline.", 10.8, 11.4),
                ("But", 11.6, 11.8),
                ("then", 11.8, 12.0),
                ("more", 12.0, 12.3),
                ("context.", 12.3, 12.8),
            ],
            segment_text="A great punchline. But then more context.",
            segment_start=10.0,
            segment_end=12.8,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=11.4,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=2.0,
            max_sentence_extension=3.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 11.4
    assert speech["end"]["natural_boundary_at_original"] == "sentence"
    assert speech["end"]["decision"] == "unchanged"
    assert any(
        "End boundary unchanged despite available extension headroom" in item
        for item in rc.evidence.trade_offs_accepted
    )


def test_candidate_near_minimum_duration_completes_current_sentence():
    brain = _brain(
        _transcript(
            words=[
                ("Short", 10.0, 10.3),
                ("highlight", 10.3, 11.0),
                ("continues", 11.0, 14.8),
                ("here.", 14.8, 15.6),
                ("Next", 16.0, 16.4),
                ("sentence.", 16.4, 20.0),
            ],
            segment_text="Short highlight continues here. Next sentence.",
            segment_start=10.0,
            segment_end=20.0,
        )
    )
    rc = _refine(
        brain,
        start=10.0,
        end=15.1,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=1.0,
            min_clip_duration=5.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert rc.refined_start == 10.0
    assert rc.refined_end == 15.6
    assert rc.refined_duration == 5.6
    assert rc.refined_duration >= 5.0
    assert speech["end"]["sentence_completed"] is True
    assert speech["end"]["decision"] == "sentence_end"


def test_traceability_records_original_and_final_boundaries():
    brain = _brain(
        _transcript(
            words=[
                ("A", 10.0, 10.2),
                ("complete", 10.2, 11.0),
                ("sentence.", 11.0, 14.0),
            ],
            segment_text="A complete sentence.",
            segment_start=10.0,
            segment_end=14.0,
        )
    )
    rc = _refine(
        brain,
        start=12.0,
        end=14.0,
        config=RefinementConfig(
            max_start_extension=0.5,
            max_end_extension=0.5,
            max_sentence_extension=3.0,
            min_clip_duration=1.0,
            max_clip_duration=60.0,
        ),
    )
    speech = rc.metadata["speech_boundary"]
    assert speech["start"]["original"] == 12.0
    assert speech["start"]["refined"] == 10.0
    assert speech["end"]["original"] == 14.0
    assert speech["end"]["refined"] == 14.0
    assert "Speech-aware boundary evidence" in rc.evidence.decision_trace
    assert any(
        "word timings" in item.lower()
        for item in rc.evidence.constraint_checks
    )
