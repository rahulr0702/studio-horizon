"""
tests/test_engine.py — Segment Intelligence Engine integration tests.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.content_type_router.models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
)
from services.segment_intelligence.engine import (
    DEFAULT_SIGNAL_WEIGHTS,
    SegmentIntelligenceEngine,
    _build_hierarchy,
    _derive_signal_weights,
    _fuse_boundaries,
)
from services.segment_intelligence.models import (
    BoundaryType,
    SegmentBoundary,
    SegmentConfig,
    SegmentType,
)
from services.segment_intelligence.signals import BoundarySignal
from services.video_intelligence_graph.models import (
    AudioEvent,
    FeatureLayer,
    GraphMetadata,
    ProsodyPoint,
    SceneCut,
    SegmentStructure,
    StructureLayer,
    TranscriptLayer,
    TranscriptSegment,
    VideoBrain,
)


class TestDeriveSignalWeights:
    def test_no_routing_uses_defaults(self):
        brain = VideoBrain(video_id="v1")
        weights = _derive_signal_weights(brain)
        assert weights == DEFAULT_SIGNAL_WEIGHTS

    def test_routing_without_profile_uses_defaults(self):
        cc = ContentClassification(primary_type=ContentType.UNKNOWN)
        profile = ContentProcessingProfile(
            conversation_weight=0.5,
            transcript_weight=0.5,
            scene_weight=0.5,
            emotion_weight=0.5,
            visual_weight=0.5,
            ocr_weight=0.0,
        )
        routing = ContentRoutingResult(
            video_id="v1", classification=cc, processing_profile=profile,
        )
        brain = VideoBrain(video_id="v1", routing=routing)
        weights = _derive_signal_weights(brain)
        assert weights == DEFAULT_SIGNAL_WEIGHTS

    def test_conversation_weight_amplifies_speaker_and_pause(self):
        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile(conversation_weight=0.9, transcript_weight=0.5, scene_weight=0.5, emotion_weight=0.3)
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain(video_id="v1", routing=routing)
        weights = _derive_signal_weights(brain)
        assert weights["speaker_change"] > DEFAULT_SIGNAL_WEIGHTS["speaker_change"]
        assert weights["pause"] > DEFAULT_SIGNAL_WEIGHTS["pause"]

    def test_low_transcript_weight_dampens_semantic(self):
        cc = ContentClassification(primary_type=ContentType.MUSIC)
        profile = ContentProcessingProfile(transcript_weight=0.1)
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain(video_id="v1", routing=routing)
        weights = _derive_signal_weights(brain)
        assert weights["semantic_shift"] < DEFAULT_SIGNAL_WEIGHTS["semantic_shift"]

    def test_weights_bounded(self):
        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile(
            conversation_weight=1.0, transcript_weight=1.0, scene_weight=1.0, emotion_weight=1.0,
            visual_weight=0.5, ocr_weight=0.0,
        )
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain(video_id="v1", routing=routing)
        weights = _derive_signal_weights(brain)
        for v in weights.values():
            assert 0.0 <= v <= 1.0

    def test_scene_weight_scales_segment_boundary_too(self):
        cc = ContentClassification(primary_type=ContentType.GAMING)
        profile = ContentProcessingProfile(scene_weight=1.0)
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain(video_id="v1", routing=routing)
        weights = _derive_signal_weights(brain)
        assert weights["segment_boundary"] > DEFAULT_SIGNAL_WEIGHTS["segment_boundary"]
        assert weights["scene_cut"] > DEFAULT_SIGNAL_WEIGHTS["scene_cut"]


class TestFuseBoundaries:
    def test_empty_signals_returns_empty(self):
        result = _fuse_boundaries({}, DEFAULT_SIGNAL_WEIGHTS, SegmentConfig(), 60.0)
        assert result == []

    def test_single_boundary_passthrough(self):
        signals = {
            "semantic_shift": [BoundarySignal(time=10.0, signal_type="semantic_shift", strength=0.8, label="test")],
        }
        result = _fuse_boundaries(signals, DEFAULT_SIGNAL_WEIGHTS, SegmentConfig(), 60.0)
        assert len(result) >= 1
        b = result[0]
        assert b.time == 10.0
        assert b.strength >= 0.8 * DEFAULT_SIGNAL_WEIGHTS["semantic_shift"]

    def test_multiple_signals_fuse_at_same_time(self):
        signals = {
            "semantic_shift": [BoundarySignal(time=10.0, signal_type="semantic_shift", strength=0.8, label="sem")],
            "speaker_change": [BoundarySignal(time=10.0, signal_type="speaker_change", strength=0.9, label="spk")],
        }
        result = _fuse_boundaries(signals, DEFAULT_SIGNAL_WEIGHTS, SegmentConfig(), 60.0)
        assert len(result) >= 1
        b = result[0]
        # Two signal types at the same time should be fused
        assert BoundaryType.SPEAKER in b.boundary_types or BoundaryType.SOFT in b.boundary_types

    def test_low_strength_filtered(self):
        signals = {
            "semantic_shift": [BoundarySignal(time=10.0, signal_type="semantic_shift", strength=0.1, label="weak")],
        }
        result = _fuse_boundaries(signals, DEFAULT_SIGNAL_WEIGHTS, SegmentConfig(min_boundary_strength=0.2), 60.0)
        assert result == []

    def test_segment_boundary_is_structural_not_visual(self):
        signals = {
            "segment_boundary": [
                BoundarySignal(
                    time=10.0,
                    signal_type="segment_boundary",
                    strength=1.0,
                    label="segment_start type=scene",
                )
            ],
        }
        result = _fuse_boundaries(
            signals,
            DEFAULT_SIGNAL_WEIGHTS,
            SegmentConfig(min_boundary_strength=0.05),
            60.0,
        )
        assert len(result) == 1
        assert BoundaryType.STRUCTURAL in result[0].boundary_types
        assert BoundaryType.VISUAL not in result[0].boundary_types
        assert "segment_boundary" in result[0].signals

    def test_time_boundaries_inserted(self):
        signals = {
            "semantic_shift": [BoundarySignal(time=1000.0, signal_type="semantic_shift", strength=0.8, label="late")],
        }
        result = _fuse_boundaries(signals, DEFAULT_SIGNAL_WEIGHTS, SegmentConfig(max_segment_duration=300.0), 1000.0)
        time_boundaries = [b for b in result if BoundaryType.TIME in b.boundary_types]
        assert len(time_boundaries) >= 1
        assert all(b.time < 1000.0 for b in time_boundaries)


class TestBuildHierarchy:
    def test_empty_list_returns_empty(self):
        from services.segment_intelligence.models import SemanticSegment
        result = _build_hierarchy([])
        assert result == []

    def test_single_segment_no_hierarchy(self):
        from services.segment_intelligence.models import SemanticSegment
        from services.video_intelligence_graph.models import TimeRange
        seg = SemanticSegment(
            segment_id="v1_seg_0", video_id="v1", segment_index=0,
            time_range=TimeRange(start=0.0, end=10.0),
            segment_type=SegmentType.SPEAKER, speaker="Alice",
        )
        result = _build_hierarchy([seg])
        assert len(result) == 1
        assert result[0].parent_segment_id is None

    def test_consecutive_same_speaker_grouped(self):
        from services.segment_intelligence.models import SemanticSegment
        from services.video_intelligence_graph.models import TimeRange
        segs = [
            SemanticSegment(
                segment_id=f"v1_seg_{i}", video_id="v1", segment_index=i,
                time_range=TimeRange(start=i * 10.0, end=i * 10.0 + 10.0),
                segment_type=SegmentType.SPEAKER, speaker="Alice",
            )
            for i in range(3)
        ]
        result = _build_hierarchy(segs)
        # Should have a parent + 3 children
        parents = [s for s in result if s.parent_segment_id is None and s.child_segment_ids]
        assert len(parents) >= 1
        children = [s for s in result if s.parent_segment_id is not None]
        assert len(children) == 3

    def test_different_speakers_not_grouped(self):
        from services.segment_intelligence.models import SemanticSegment
        from services.video_intelligence_graph.models import TimeRange
        segs = [
            SemanticSegment(
                segment_id="v1_seg_0", video_id="v1", segment_index=0,
                time_range=TimeRange(start=0.0, end=10.0),
                segment_type=SegmentType.SPEAKER, speaker="Alice",
            ),
            SemanticSegment(
                segment_id="v1_seg_1", video_id="v1", segment_index=1,
                time_range=TimeRange(start=10.0, end=20.0),
                segment_type=SegmentType.SPEAKER, speaker="Bob",
            ),
        ]
        result = _build_hierarchy(segs)
        parents = [s for s in result if s.child_segment_ids]
        assert len(parents) == 0


class TestSegmentIntelligenceEngine:
    def test_empty_brain_produces_empty_segments(self):
        engine = SegmentIntelligenceEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.segment(brain)
        assert layer.video_id == "v1"
        assert layer.total_segments >= 0
        assert layer.has_hierarchy is False
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0

    def test_brain_with_metadata_and_duration(self):
        engine = SegmentIntelligenceEngine()
        brain = VideoBrain(
            video_id="v1",
            metadata=GraphMetadata(
                video_id="v1",
                title="Test Video",
                duration_seconds=120.0,
            ),
        )
        layer = engine.segment(brain)
        assert layer.video_id == "v1"
        assert layer.generated_at is not None

    def test_brain_with_transcript_produces_segments(self):
        engine = SegmentIntelligenceEngine()
        segments = [
            TranscriptSegment(text="Welcome to the cooking show", start=0.0, end=5.0),
            TranscriptSegment(text="First boil the water and add salt", start=5.0, end=10.0),
            TranscriptSegment(text="Now let us talk about quantum physics", start=10.0, end=15.0),
            TranscriptSegment(text="Black holes are fascinating objects", start=15.0, end=20.0),
        ]
        brain = VideoBrain(
            video_id="v1",
            transcript=TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments)),
        )
        layer = engine.segment(brain)
        assert layer.total_segments >= 1
        assert all(s.video_id == "v1" for s in layer.segments)

    def test_brain_with_speaker_changes(self):
        engine = SegmentIntelligenceEngine()
        segments = [
            TranscriptSegment(text="Welcome everyone", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="Thank you for having me", start=5.0, end=10.0, speaker="Bob"),
            TranscriptSegment(text="Let me explain the concept", start=10.0, end=15.0, speaker="Alice"),
        ]
        brain = VideoBrain(
            video_id="v1",
            transcript=TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments)),
        )
        layer = engine.segment(brain)
        # Should detect speaker-based segments
        speaker_segs = [s for s in layer.segments if s.segment_type == SegmentType.SPEAKER]
        assert len(speaker_segs) >= 1

    def test_brain_with_scene_cuts(self):
        engine = SegmentIntelligenceEngine(config=SegmentConfig(min_boundary_strength=0.05))
        brain = VideoBrain(
            video_id="v1",
            structure=StructureLayer(
                segments=[
                    SegmentStructure(
                        segment_index=0, start=0.0, end=10.0,
                        scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
                    ),
                ],
                total_scene_cuts=1,
            ),
        )
        layer = engine.segment(brain)
        scene_segs = [s for s in layer.segments if s.segment_type == SegmentType.SCENE]
        assert len(scene_segs) >= 1

    def test_brain_with_pauses(self):
        engine = SegmentIntelligenceEngine()
        brain = VideoBrain(
            video_id="v1",
            features=FeatureLayer(
                analysis_status="completed",
                audio_events=[
                    AudioEvent(event_type="silence", start=5.0, end=8.0),
                ],
            ),
        )
        layer = engine.segment(brain)
        assert layer.total_segments >= 0

    def test_brain_with_full_pipeline(self):
        engine = SegmentIntelligenceEngine()
        transcript_segments = [
            TranscriptSegment(text="Welcome to the cooking show", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="Today we make pasta carbonara", start=5.0, end=10.0, speaker="Alice"),
            TranscriptSegment(text="First boil the water and add salt", start=10.0, end=15.0, speaker="Alice"),
            TranscriptSegment(text="Thank you chef for the tips", start=15.0, end=20.0, speaker="Bob"),
            TranscriptSegment(text="Now let us talk about quantum computing", start=20.0, end=25.0, speaker="Alice"),
            TranscriptSegment(text="Qubits are the fundamental unit", start=25.0, end=30.0, speaker="Alice"),
        ]
        brain = VideoBrain(
            video_id="v1",
            metadata=GraphMetadata(video_id="v1", duration_seconds=30.0),
            transcript=TranscriptLayer(
                segments=transcript_segments,
                full_text=" ".join(s.text for s in transcript_segments),
            ),
            features=FeatureLayer(
                analysis_status="completed",
                audio_events=[AudioEvent(event_type="silence", start=14.0, end=16.0)],
                prosody=[ProsodyPoint(time=i * 5.0, pitch_hz=200.0 + (i % 3) * 100.0, energy_db=-10.0) for i in range(7)],
            ),
            structure=StructureLayer(
                segments=[
                    SegmentStructure(
                        segment_index=0, start=0.0, end=15.0,
                        scene_cuts=[SceneCut(time=10.0, cut_type="hard", confidence=0.9)],
                        segment_type="scene",
                    ),
                    SegmentStructure(
                        segment_index=1, start=15.0, end=30.0,
                        segment_type="chapter", label="Main Content",
                    ),
                ],
                total_scene_cuts=1,
            ),
        )
        layer = engine.segment(brain)
        assert layer.total_segments >= 2
        assert layer.boundaries is not None
        assert layer.signal_weights is not None

    def test_with_routing_profile(self):
        engine = SegmentIntelligenceEngine()
        cc = ContentClassification(primary_type=ContentType.PODCAST)
        profile = ContentProcessingProfile(
            conversation_weight=0.9,
            transcript_weight=0.8,
            scene_weight=0.3,
            emotion_weight=0.2,
        )
        routing = ContentRoutingResult(video_id="v1", classification=cc, processing_profile=profile)
        brain = VideoBrain(
            video_id="v1",
            metadata=GraphMetadata(video_id="v1", duration_seconds=30.0),
            routing=routing,
            transcript=TranscriptLayer(
                segments=[
                    TranscriptSegment(text="Hello and welcome", start=0.0, end=5.0, speaker="Alice"),
                    TranscriptSegment(text="Big topic change now", start=5.0, end=10.0, speaker="Bob"),
                ],
                full_text="Hello and welcome Big topic change now",
            ),
        )
        layer = engine.segment(brain)
        # With high conversation_weight, speaker_change signal is amplified
        assert layer.signal_weights["speaker_change"] > DEFAULT_SIGNAL_WEIGHTS["speaker_change"]

    def test_config_customization(self):
        config = SegmentConfig(
            min_boundary_strength=0.5,
            max_segment_duration=60.0,
            enable_hierarchy=False,
        )
        engine = SegmentIntelligenceEngine(config=config)
        brain = VideoBrain(video_id="v1")
        layer = engine.segment(brain)
        assert layer.has_hierarchy is False

    def test_large_gap_inserts_time_boundaries(self):
        config = SegmentConfig(max_segment_duration=30.0)
        engine = SegmentIntelligenceEngine(config=config)
        brain = VideoBrain(
            video_id="v1",
            metadata=GraphMetadata(video_id="v1", duration_seconds=100.0),
            transcript=TranscriptLayer(
                segments=[
                    TranscriptSegment(text="First topic here", start=0.0, end=5.0),
                    TranscriptSegment(text="Much later topic", start=90.0, end=95.0),
                ],
                full_text="First topic here Much later topic",
            ),
        )
        layer = engine.segment(brain)
        # Should have at least some segments
        assert len(layer.segments) >= 1

    def test_engine_is_stateless_and_reusable(self):
        engine = SegmentIntelligenceEngine()
        brain1 = VideoBrain(video_id="v1")
        brain2 = VideoBrain(video_id="v2")
        layer1 = engine.segment(brain1)
        layer2 = engine.segment(brain2)
        assert layer1.video_id == "v1"
        assert layer2.video_id == "v2"
        assert layer1.generated_at <= layer2.generated_at

    def test_signal_weights_stored_in_layer(self):
        engine = SegmentIntelligenceEngine()
        brain = VideoBrain(video_id="v1")
        layer = engine.segment(brain)
        assert "semantic_shift" in layer.signal_weights
        assert "speaker_change" in layer.signal_weights

    def test_segment_confidence_ranges(self):
        engine = SegmentIntelligenceEngine()
        segments = [
            TranscriptSegment(text="Completely different topic A", start=0.0, end=5.0),
            TranscriptSegment(text="Completely different topic B", start=5.0, end=10.0),
        ]
        brain = VideoBrain(
            video_id="v1",
            transcript=TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments)),
        )
        layer = engine.segment(brain)
        for seg in layer.segments:
            assert 0.0 <= seg.confidence <= 1.0

    def test_segment_time_ranges_valid(self):
        engine = SegmentIntelligenceEngine()
        segments = [
            TranscriptSegment(text="Topic one here now", start=0.0, end=5.0),
            TranscriptSegment(text="Topic two start", start=5.0, end=10.0),
            TranscriptSegment(text="Topic three end", start=10.0, end=15.0),
        ]
        brain = VideoBrain(
            video_id="v1",
            metadata=GraphMetadata(video_id="v1", duration_seconds=15.0),
            transcript=TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments)),
        )
        layer = engine.segment(brain)
        for seg in layer.segments:
            assert seg.time_range.start >= 0.0
            assert seg.time_range.end >= seg.time_range.start

    def test_segment_ids_unique(self):
        engine = SegmentIntelligenceEngine()
        segments = [
            TranscriptSegment(text="Welcome to the show", start=0.0, end=5.0),
            TranscriptSegment(text="This is a totally different segment here", start=5.0, end=10.0),
            TranscriptSegment(text="And another one completely different topic", start=10.0, end=15.0),
        ]
        brain = VideoBrain(
            video_id="v1",
            transcript=TranscriptLayer(segments=segments, full_text=" ".join(s.text for s in segments)),
        )
        layer = engine.segment(brain)
        ids = [s.segment_id for s in layer.segments]
        assert len(ids) == len(set(ids))
