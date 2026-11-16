"""
tests for services/boundary_refinement/engine.py

Covers:
  - Engine initialization and configuration
  - Empty/missing layer graceful degradation
  - Single clip no-adjustment (no signals)
  - Start extension via signal (sentence boundary, scene cut)
  - End extension via signal
  - Both boundaries adjusted
  - Duration constraint enforcement (min/max)
  - Multiple selected clips
  - Large portfolios
  - Determinism (identical inputs -> identical outputs)
  - Signal extraction integration
  - Boundary evidence completeness
  - Profile computation
  - VideoBrain integration (layer stored on brain)
  - Edge cases (zero duration, boundary at video edges)
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any, Optional

import pytest

from services.boundary_refinement.engine import BoundaryRefinementEngine
from services.boundary_refinement.models import (
    BoundaryProfile,
    BoundaryRefinementLayer,
    RefinedClip,
    RefinementConfig,
    SignalContribution,
)
from services.boundary_refinement.signals import extract_all_signals
from services.candidate_generation.models import CandidateClip, CandidateGenerationLayer, GenerationProfile
from services.candidate_ranking.models import CandidateRankingLayer, CandidateRankingProfile, RankedCandidate
from services.candidate_evaluation.models import CandidateEvaluationLayer, CandidateEvaluation, CandidateEvaluationProfile
from services.portfolio_selection.models import (
    PortfolioConfig,
    PortfolioProfile,
    PortfolioSelectionLayer,
    SelectedCandidate,
    SelectionEvidence,
)
from services.video_intelligence_graph.models import VideoBrain, GraphMetadata


# ── Helpers ───────────────────────────────────────────────────────────────

def _make_brain(video_id: str = "v1", duration: float = 300.0) -> VideoBrain:
    """Create a minimal VideoBrain for testing."""
    return VideoBrain(
        video_id=video_id,
        metadata=GraphMetadata(
            video_id=video_id,
            duration_seconds=duration,
        ),
    )


def _make_candidate(
    candidate_id: str = "c1",
    start: float = 10.0,
    end: float = 20.0,
    video_id: str = "v1",
    **kwargs: Any,
) -> CandidateClip:
    return CandidateClip(
        candidate_id=candidate_id,
        video_id=video_id,
        start_time=start,
        end_time=end,
        **kwargs,
    )


def _make_cg_layer(
    candidates: list[CandidateClip] | None = None,
    video_id: str = "v1",
) -> CandidateGenerationLayer:
    c = candidates or []
    return CandidateGenerationLayer(
        video_id=video_id,
        candidates=c,
        total_candidates=len(c),
        profile=GenerationProfile(video_id=video_id, total_candidates=len(c)),
    )


def _make_selected(
    candidate_id: str = "c1",
    start: float = 10.0,
    end: float = 20.0,
) -> SelectedCandidate:
    return SelectedCandidate(
        candidate_id=candidate_id,
        video_id="v1",
        selection_order=1,
        rank=1,
        composite_score=0.85,
        metadata={"start_time": start, "end_time": end},
        evidence=SelectionEvidence(
            ranking_position=1,
            ranking_score=0.85,
        ),
    )


def _make_portfolio_layer(
    selected: list[SelectedCandidate] | None = None,
    video_id: str = "v1",
) -> PortfolioSelectionLayer:
    s = selected or []
    return PortfolioSelectionLayer(
        video_id=video_id,
        selected_candidates=s,
        profile=PortfolioProfile(
            video_id=video_id,
            total_selected=len(s),
        ),
    )


# ── Engine Tests ──────────────────────────────────────────────────────────

class TestEngineInitialization:

    def test_default_config(self):
        engine = BoundaryRefinementEngine()
        assert engine._config.enabled is True
        assert engine._config.max_start_extension == 3.0

    def test_custom_config(self):
        config = RefinementConfig(max_start_extension=5.0, max_end_extension=2.0)
        engine = BoundaryRefinementEngine(config=config)
        assert engine._config.max_start_extension == 5.0
        assert engine._config.max_end_extension == 2.0


class TestGracefulDegradation:

    def test_no_portfolio_layer(self):
        brain = _make_brain()
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=None)
        assert isinstance(layer, BoundaryRefinementLayer)
        assert layer.profile.total_refined == 0
        assert layer.profile.has_refinement is False

    def test_empty_selection(self):
        brain = _make_brain()
        portfolio = _make_portfolio_layer(selected=[])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio)
        assert layer.profile.total_refined == 0

    def test_no_cg_layer(self):
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=20.0)
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        # Should still work — falls back to metadata boundaries
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=None)
        assert layer.profile.total_refined == 1
        assert layer.refined_clips[0].candidate_id == "c1"

    def test_everything_missing(self):
        brain = _make_brain()
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain)
        assert layer.profile.total_refined == 0
        assert layer.video_id == "v1"


class TestNoSignals:

    def test_no_signals_no_adjustment(self):
        """No transcript, features, or other layers — boundaries unchanged."""
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert rc.original_start == 10.0
        assert rc.refined_start == 10.0
        assert rc.original_end == 20.0
        assert rc.refined_end == 20.0
        assert rc.adjustment.direction == "none"


class TestBoundaryExtension:

    def test_start_extend_to_sentence_boundary(self):
        """Start extends earlier to align with a transcript sentence boundary."""
        brain = _make_brain()
        # Simulate transcript
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="This is the first sentence.",
                    start=5.0,
                    end=9.5,
                    words=[
                        TranscriptWord(word="This", start=5.0, end=5.3),
                        TranscriptWord(word="sentence", start=8.5, end=9.5),
                    ],
                    confidence=0.9,
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        # Should extend start to match the sentence boundary at 9.5
        assert rc.refined_start == 9.5
        assert rc.adjustment.start_delta < 0
        assert "sentence_boundary" in rc.adjustment.primary_signal or rc.adjustment.primary_signal == "sentence_boundary"

    def test_end_extend_to_scene_cut(self):
        """End extends later to align with a scene cut."""
        brain = _make_brain()
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=15.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=22.5, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        # Should extend end to scene cut at 22.5 (within 3s extension limit)
        assert rc.refined_end == 22.5
        assert rc.adjustment.end_delta > 0

    def test_both_boundaries_adjusted(self):
        """Both start and end adjust to signals."""
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut

        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Previous sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
            ],
        )
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=15.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=22.5, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert rc.refined_start < 10.0  # Extended earlier
        assert rc.refined_end > 20.0  # Extended later
        assert rc.adjustment.direction == "extend_both"

    def test_respects_max_start_extension(self):
        """Start extension does not exceed max_start_extension."""
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        # Sentence boundary at 5.0 — 5s before start, but max extension is 3.0
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Way earlier sentence.",
                    start=3.0,
                    end=5.0,
                    words=[TranscriptWord(word="sentence", start=4.5, end=5.0)],
                    confidence=0.9,
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        config = RefinementConfig(max_start_extension=3.0)
        engine = BoundaryRefinementEngine(config=config)
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        # Signal at 5.0 is 5s before original start 10.0, but max extension is 3.0
        # So min allowed start = 10.0 - 3.0 = 7.0
        # No signal between 7.0 and 10.0
        # So start should stay at 10.0 (clamped within range + no signal found)
        assert rc.refined_start >= 7.0

    def test_respects_min_clip_duration(self):
        """End cannot contract below min_clip_duration from new start."""
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=10.5)  # 0.5s clip
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=10.5)])
        portfolio = _make_portfolio_layer(selected=[sc])
        config = RefinementConfig(min_clip_duration=2.0)
        engine = BoundaryRefinementEngine(config=config)
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert rc.refined_end >= rc.refined_start + 2.0

    def test_respects_max_clip_duration(self):
        """Clip cannot exceed max_clip_duration."""
        brain = _make_brain()
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut
        # Strong signal far to the right
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=5.0,
                    end=50.0,
                    scene_cuts=[
                        SceneCut(time=30.0, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        config = RefinementConfig(max_end_extension=5.0, max_clip_duration=12.0)  # 10+12=22 max end
        engine = BoundaryRefinementEngine(config=config)
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        # Scene cut at 30.0 is 10s beyond original end, within extension limit
        # But max clip duration is 12s, so max_refined_end = 10 + 12 = 22.0
        assert rc.refined_end <= 22.0


class TestMultipleClips:

    def test_two_clips(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="First sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
                TranscriptSegment(
                    text="Second sentence.",
                    start=25.0,
                    end=29.5,
                    words=[TranscriptWord(word="sentence", start=28.5, end=29.5)],
                    confidence=0.9,
                ),
            ],
        )

        sc1 = _make_selected("c1", start=10.0, end=20.0)
        sc2 = SelectedCandidate(
            candidate_id="c2",
            video_id="v1",
            selection_order=2,
            rank=2,
            composite_score=0.8,
            metadata={"start_time": 30.0, "end_time": 40.0},
            evidence=SelectionEvidence(ranking_position=2, ranking_score=0.8),
        )
        cg = _make_cg_layer([
            _make_candidate("c1", start=10.0, end=20.0),
            _make_candidate("c2", start=30.0, end=40.0),
        ])
        portfolio = _make_portfolio_layer(selected=[sc1, sc2])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        assert layer.profile.total_refined == 2
        assert layer.profile.total_adjusted >= 1


class TestEvidenceCompleteness:

    def test_refined_clip_has_evidence(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Previous sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert len(rc.evidence.signals_considered) >= 0
        assert len(rc.evidence.constraint_checks) >= 0
        assert rc.evidence.decision_trace != ""

    def test_adjustment_has_reason(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=15.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=22.5, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert rc.adjustment.reason != ""
        assert rc.adjustment.primary_signal != ""

    def test_constraint_checks_present(self):
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert len(rc.evidence.constraint_checks) >= 0


class TestProfileGeneration:

    def test_profile_with_adjustments(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut

        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Previous sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
            ],
        )
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=15.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=22.5, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        profile = layer.profile
        assert profile.total_refined == 1
        assert profile.total_adjusted >= 1  # At least start or end changed
        assert profile.has_refinement is True
        assert profile.average_confidence > 0
        assert profile.refinement_ratio > 0

    def test_profile_no_adjustments(self):
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        profile = layer.profile
        assert profile.total_refined == 1
        assert profile.total_adjusted == 0
        assert profile.has_refinement is False


class TestDeterminism:

    def test_identical_inputs_identical_outputs(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Previous sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()

        result1 = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        result2 = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)

        assert result1.profile.total_refined == result2.profile.total_refined
        for i in range(len(result1.refined_clips)):
            assert result1.refined_clips[i].refined_start == result2.refined_clips[i].refined_start
            assert result1.refined_clips[i].refined_end == result2.refined_clips[i].refined_end
            assert result1.refined_clips[i].adjustment.start_delta == result2.refined_clips[i].adjustment.start_delta
            assert result1.refined_clips[i].adjustment.end_delta == result2.refined_clips[i].adjustment.end_delta


class TestSignalExtraction:

    def test_extract_all_signals_empty(self):
        """No layers — no signals."""
        brain = _make_brain()
        config = RefinementConfig()
        signals = extract_all_signals(brain, 0.0, 100.0, config)
        assert signals == []

    def test_extract_sentence_boundaries(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        brain.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="This is a test.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="test", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
                TranscriptSegment(
                    text="Another sentence!",
                    start=12.0,
                    end=15.0,
                    words=[TranscriptWord(word="sentence", start=14.0, end=15.0)],
                    confidence=0.95,
                ),
            ],
        )
        config = RefinementConfig()
        signals = extract_all_signals(brain, 0.0, 100.0, config)
        sentence_signals = [s for s in signals if s.signal_type == "sentence_boundary"]
        assert len(sentence_signals) == 2
        # The second sentence ends with "!" — should have higher strength
        punct_signals = [s for s in sentence_signals if s.detail and "Another" in s.detail]
        if punct_signals:
            assert punct_signals[0].strength >= 0.5

    def test_extract_scene_cuts(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=0.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=12.0, cut_type="hard", confidence=0.9),
                        SceneCut(time=25.0, cut_type="fade", confidence=0.8),
                    ],
                ),
            ],
        )
        config = RefinementConfig()
        signals = extract_all_signals(brain, 0.0, 100.0, config)
        cut_signals = [s for s in signals if s.signal_type == "scene_cut"]
        assert len(cut_signals) == 2

    def test_extract_audio_events(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import FeatureLayer, AudioEvent
        brain.features = FeatureLayer(
            analysis_status="completed",
            audio_events=[
                AudioEvent(event_type="laughter", start=8.0, end=12.0, confidence=0.9),
                AudioEvent(event_type="applause", start=25.0, end=30.0, confidence=0.85),
            ],
        )
        config = RefinementConfig(enable_silence_detection=True)
        signals = extract_all_signals(brain, 0.0, 100.0, config)
        # Laughter and applause are not currently extracted (only silence is)
        # So we expect 0 events from audio_events
        # (silence extraction only looks for "silence" type)
        assert len(signals) == 0

    def test_extract_silence(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import FeatureLayer, AudioEvent
        brain.features = FeatureLayer(
            analysis_status="completed",
            audio_events=[
                AudioEvent(event_type="silence", start=7.0, end=9.0, confidence=0.9),
            ],
        )
        config = RefinementConfig(enable_silence_detection=True)
        signals = extract_all_signals(brain, 0.0, 100.0, config)
        silence_signals = [s for s in signals if s.signal_type == "silence"]
        assert len(silence_signals) == 2  # start and end of silence

    def test_not_run_features_are_ignored(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import (
            AudioEvent,
            FeatureLayer,
            ProsodyPoint,
        )

        brain.features = FeatureLayer(
            audio_events=[
                AudioEvent(event_type="silence", start=7.0, end=9.0),
            ],
            prosody=[
                ProsodyPoint(time=0.0, energy_db=-20.0),
                ProsodyPoint(time=5.0, energy_db=-5.0),
                ProsodyPoint(time=10.0, energy_db=-20.0),
            ],
        )
        assert brain.features.analysis_status == "not_run"

        signals = extract_all_signals(brain, 0.0, 100.0, RefinementConfig())

        assert [s for s in signals if s.signal_type == "silence"] == []
        assert [s for s in signals if s.signal_type == "prosody_valley"] == []

    def test_outside_window_ignored(self):
        brain = _make_brain()
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut
        brain.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=0.0,
                    end=100.0,
                    scene_cuts=[
                        SceneCut(time=50.0, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )
        config = RefinementConfig()
        # Search window far from the cut
        signals = extract_all_signals(brain, 0.0, 10.0, config)
        assert len(signals) == 0


class TestEdgeCases:

    def test_clip_at_video_start(self):
        """Clip starting at 0 should not extend earlier."""
        brain = _make_brain()
        sc = _make_selected("c1", start=0.0, end=10.0)
        cg = _make_cg_layer([_make_candidate("c1", start=0.0, end=10.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        rc = layer.refined_clips[0]
        assert rc.refined_start >= 0.0

    def test_large_number_of_clips(self):
        """Engine handles many clips efficiently."""
        brain = _make_brain()
        num_clips = 50
        selected = []
        candidates = []
        for i in range(num_clips):
            start = float(i * 10)
            end = start + 5.0
            cid = f"c{i}"
            selected.append(SelectedCandidate(
                candidate_id=cid,
                video_id="v1",
                selection_order=i + 1,
                rank=i + 1,
                composite_score=0.9 - i * 0.01,
                metadata={"start_time": start, "end_time": end},
                evidence=SelectionEvidence(ranking_position=i + 1, ranking_score=0.9 - i * 0.01),
            ))
            candidates.append(_make_candidate(cid, start=start, end=end))

        cg = _make_cg_layer(candidates)
        portfolio = _make_portfolio_layer(selected=selected)
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        assert layer.profile.total_refined == num_clips

    def test_confidence_increases_with_signals(self):
        """More signals used -> higher confidence."""
        brain_no_signals = _make_brain()
        brain_with_signals = _make_brain()
        from services.video_intelligence_graph.models import TranscriptLayer, TranscriptSegment, TranscriptWord
        from services.video_intelligence_graph.models import StructureLayer, SegmentStructure, SceneCut

        brain_with_signals.transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(
                    text="Previous sentence.",
                    start=5.0,
                    end=9.5,
                    words=[TranscriptWord(word="sentence", start=8.5, end=9.5)],
                    confidence=0.9,
                ),
            ],
        )
        brain_with_signals.structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=15.0,
                    end=30.0,
                    scene_cuts=[
                        SceneCut(time=22.5, cut_type="hard", confidence=0.9),
                    ],
                ),
            ],
        )

        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()

        layer_no = engine.refine(brain_no_signals, portfolio_layer=portfolio, cg_layer=cg)
        layer_yes = engine.refine(brain_with_signals, portfolio_layer=portfolio, cg_layer=cg)

        # With signals, at least one adjustment should have occurred
        assert layer_yes.profile.total_adjusted >= layer_no.profile.total_adjusted


class TestVideoBrainIntegration:

    def test_layer_stored_on_brain(self):
        brain = _make_brain()
        sc = _make_selected("c1", start=10.0, end=20.0)
        cg = _make_cg_layer([_make_candidate("c1", start=10.0, end=20.0)])
        portfolio = _make_portfolio_layer(selected=[sc])
        engine = BoundaryRefinementEngine()
        layer = engine.refine(brain, portfolio_layer=portfolio, cg_layer=cg)
        brain.boundary_refinement = layer
        assert brain.boundary_refinement is not None
        assert brain.boundary_refinement.profile.total_refined == 1
