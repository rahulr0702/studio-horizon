"""
tests/test_signals.py — Segment Intelligence signal extractor tests.
"""

from __future__ import annotations

import pytest

from services.segment_intelligence.signals import (
    BoundarySignal,
    extract_all_signals,
    extract_chapter_markers,
    extract_pause_boundaries,
    extract_prosody_changes,
    extract_scene_cuts,
    extract_segment_boundaries,
    extract_semantic_shifts,
    extract_speaker_changes,
)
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


class TestExtractSemanticShifts:
    def test_none_transcript_returns_empty(self):
        assert extract_semantic_shifts(None) == []

    def test_single_segment_returns_empty(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Hello world", start=0.0, end=5.0),
        ])
        assert extract_semantic_shifts(t) == []

    def test_similar_segments_low_shift(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="we discuss technology and science in the podcast episode today", start=0.0, end=5.0),
            TranscriptSegment(text="we discuss technology and science in this podcast episode today", start=5.0, end=10.0),
        ])
        signals = extract_semantic_shifts(t)
        # Near-identical text should produce low shift (below 0.2 threshold)
        assert len(signals) == 0

    def test_different_topics_detect_boundary(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Welcome to the podcast episode about cooking pasta", start=0.0, end=5.0),
            TranscriptSegment(text="Now let us talk about quantum physics and black holes", start=5.0, end=10.0),
        ])
        signals = extract_semantic_shifts(t)
        assert len(signals) >= 1
        sig = signals[0]
        assert sig.signal_type == "semantic_shift"
        assert sig.strength > 0.2
        assert sig.time > 0

    def test_multiple_segments_multiple_boundaries(self):
        segments = []
        topics = [
            "Welcome to the cooking show today we make pasta",
            "First boil the water and add salt to the pot",
            "Now let us talk about quantum computing algorithms",
            "Qubits and superposition are fundamental concepts",
            "And finally here is the weather forecast for today",
        ]
        for i, text in enumerate(topics):
            segments.append(TranscriptSegment(
                text=text, start=i * 5.0, end=i * 5.0 + 4.0,
            ))
        t = TranscriptLayer(segments=segments)
        signals = extract_semantic_shifts(t)
        # Should detect boundaries between different topics
        assert len(signals) >= 2

    def test_empty_text_segments(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="", start=0.0, end=5.0),
            TranscriptSegment(text="", start=5.0, end=10.0),
        ])
        signals = extract_semantic_shifts(t)
        assert signals == []


class TestExtractSpeakerChanges:
    def test_none_transcript_returns_empty(self):
        assert extract_speaker_changes(None) == []

    def test_no_speaker_attribution_returns_empty(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Hello", start=0.0, end=5.0),
            TranscriptSegment(text="World", start=5.0, end=10.0),
        ])
        assert extract_speaker_changes(t) == []

    def test_single_speaker_no_change(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Hello", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="World", start=5.0, end=10.0, speaker="Alice"),
        ])
        assert extract_speaker_changes(t) == []

    def test_speaker_change_detected(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Hello", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="Hi there", start=5.0, end=10.0, speaker="Bob"),
        ])
        signals = extract_speaker_changes(t)
        assert len(signals) == 1
        assert signals[0].signal_type == "speaker_change"
        assert signals[0].strength == 0.9
        assert "Alice" in signals[0].label and "Bob" in signals[0].label

    def test_multiple_speaker_changes(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="A1", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="B1", start=5.0, end=10.0, speaker="Bob"),
            TranscriptSegment(text="A2", start=10.0, end=15.0, speaker="Alice"),
            TranscriptSegment(text="B2", start=15.0, end=20.0, speaker="Bob"),
        ])
        signals = extract_speaker_changes(t)
        assert len(signals) == 3  # Alice→Bob, Bob→Alice, Alice→Bob

    def test_speaker_change_at_edge(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Only one", start=0.0, end=5.0, speaker="Alice"),
        ])
        assert extract_speaker_changes(t) == []

    def test_mixed_speaker_and_no_speaker(self):
        t = TranscriptLayer(segments=[
            TranscriptSegment(text="Text", start=0.0, end=5.0, speaker="Alice"),
            TranscriptSegment(text="More", start=5.0, end=10.0),  # no speaker
            TranscriptSegment(text="Done", start=10.0, end=15.0, speaker="Bob"),
        ])
        signals = extract_speaker_changes(t)
        # Only Alice→(none) and (none)→Bob transitions, no speaker→speaker change
        assert len(signals) == 0


class TestExtractPauseBoundaries:
    def test_none_features_returns_empty(self):
        assert extract_pause_boundaries(None) == []

    def test_no_audio_events_returns_empty(self):
        f = FeatureLayer(analysis_status="completed")
        assert extract_pause_boundaries(f) == []

    def test_not_run_audio_events_are_ignored(self):
        f = FeatureLayer(audio_events=[
            AudioEvent(event_type="silence", start=10.0, end=13.0),
        ])
        assert f.analysis_status == "not_run"
        assert extract_pause_boundaries(f) == []

    def test_short_pauses_ignored(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=5.0, end=6.0),  # 1s < 2s threshold
        ])
        assert extract_pause_boundaries(f) == []

    def test_real_fixture_sized_silence_is_not_a_pause(self):
        """The 60s real fixture's longest silence is 1.022s, not a 2s pause."""
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=4.0, end=5.022),
        ])
        assert extract_pause_boundaries(f) == []

    def test_threshold_is_inclusive_at_exactly_two_seconds(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=5.0, end=7.0),
        ])
        signals = extract_pause_boundaries(f)
        assert len(signals) == 1
        assert signals[0].strength == 0.0

    def test_long_pause_detected(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=10.0, end=13.0),  # 3s > 2s threshold
        ])
        signals = extract_pause_boundaries(f)
        assert len(signals) == 1
        assert signals[0].signal_type == "pause"
        assert signals[0].strength > 0

    def test_pause_strength_scales_with_duration(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=5.0, end=15.0),  # 10s pause
        ])
        signals = extract_pause_boundaries(f)
        assert signals[0].strength > 0.5

    def test_non_silence_events_ignored(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="music", start=0.0, end=5.0),
            AudioEvent(event_type="applause", start=5.0, end=10.0),
        ])
        assert extract_pause_boundaries(f) == []

    def test_custom_threshold(self):
        f = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=5.0, end=6.5),  # 1.5s
        ])
        signals = extract_pause_boundaries(f, pause_threshold=1.0)
        assert len(signals) == 1


class TestExtractSceneCuts:
    def test_none_structure_returns_empty(self):
        assert extract_scene_cuts(None) == []

    def test_no_segments_returns_empty(self):
        s = StructureLayer()
        assert extract_scene_cuts(s) == []

    def test_scene_cut_extracted(self):
        s = StructureLayer(segments=[
            SegmentStructure(
                segment_index=0, start=0.0, end=10.0,
                scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
            ),
        ])
        signals = extract_scene_cuts(s)
        hard_cuts = [sig for sig in signals if sig.signal_type == "scene_cut" and "cut_type=hard" in sig.label]
        assert len(hard_cuts) >= 1
        assert hard_cuts[0].strength > 0.7

    def test_softer_cut_types_lower_strength(self):
        s = StructureLayer(segments=[
            SegmentStructure(
                segment_index=0, start=0.0, end=10.0,
                scene_cuts=[SceneCut(time=5.0, cut_type="dissolve", confidence=0.8)],
            ),
        ])
        signals = extract_scene_cuts(s)
        dissolve_cuts = [sig for sig in signals if "cut_type=dissolve" in sig.label]
        assert dissolve_cuts[0].strength < 0.7

    def test_coincident_segment_start_is_not_a_second_scene_cut(self):
        """A cut at a segment start is one visual event, not two."""
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="scene"),
            SegmentStructure(
                segment_index=1,
                start=10.0,
                end=20.0,
                segment_type="scene",
                scene_cuts=[SceneCut(time=10.0, cut_type="hard", confidence=0.9)],
            ),
        ])

        cuts = extract_scene_cuts(s)
        boundaries = extract_segment_boundaries(s)

        assert len(cuts) == 1
        assert cuts[0].signal_type == "scene_cut"
        assert cuts[0].time == 10.0
        # t=0 is implicit; the start at 10.0 is already represented by the cut.
        assert boundaries == []

    def test_segment_boundary_without_cut_is_distinct(self):
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="scene"),
            SegmentStructure(segment_index=1, start=10.0, end=20.0, segment_type="scene"),
        ])

        assert extract_scene_cuts(s) == []
        boundaries = extract_segment_boundaries(s)
        assert len(boundaries) == 1
        assert boundaries[0].signal_type == "segment_boundary"
        assert boundaries[0].time == 10.0
        assert "segment_start" in boundaries[0].label

    def test_chapter_start_is_not_duplicated_as_segment_boundary(self):
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="scene"),
            SegmentStructure(segment_index=1, start=10.0, end=20.0, segment_type="chapter"),
        ])

        assert extract_segment_boundaries(s) == []
        chapter_markers = extract_chapter_markers(s)
        assert [signal.time for signal in chapter_markers] == [10.0]

    def test_duplicate_cut_records_are_counted_once(self):
        s = StructureLayer(segments=[
            SegmentStructure(
                segment_index=0, start=0.0, end=10.0,
                scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
            ),
            SegmentStructure(
                segment_index=1, start=10.0, end=20.0,
                scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
            ),
        ])

        cuts = extract_scene_cuts(s)
        assert len(cuts) == 1


class TestExtractProsodyChanges:
    def test_none_features_returns_empty(self):
        assert extract_prosody_changes(None) == []

    def test_no_prosody_returns_empty(self):
        f = FeatureLayer(analysis_status="completed")
        assert extract_prosody_changes(f) == []

    def test_not_run_prosody_is_ignored(self):
        f = FeatureLayer(prosody=[
            ProsodyPoint(time=0.0, pitch_hz=100.0, energy_db=-20.0),
            ProsodyPoint(time=5.0, pitch_hz=300.0, energy_db=-5.0),
        ])
        assert f.analysis_status == "not_run"
        assert extract_prosody_changes(f) == []

    def test_single_point_returns_empty(self):
        f = FeatureLayer(analysis_status="completed", prosody=[ProsodyPoint(time=0.0, pitch_hz=100.0)])
        assert extract_prosody_changes(f) == []

    def test_prosody_change_detected(self):
        f = FeatureLayer(analysis_status="completed", prosody=[
            ProsodyPoint(time=0.0, pitch_hz=100.0, energy_db=-20.0),
            ProsodyPoint(time=5.0, pitch_hz=300.0, energy_db=-5.0),
        ])
        signals = extract_prosody_changes(f)
        assert len(signals) >= 1
        assert signals[0].signal_type == "prosody_change"

    def test_small_changes_filtered(self):
        f = FeatureLayer(analysis_status="completed", prosody=[
            ProsodyPoint(time=0.0, pitch_hz=200.0, energy_db=-10.0),
            ProsodyPoint(time=5.0, pitch_hz=205.0, energy_db=-11.0),
        ])
        signals = extract_prosody_changes(f)
        assert len(signals) == 0

    def test_partial_data_handled(self):
        f = FeatureLayer(analysis_status="completed", prosody=[
            ProsodyPoint(time=0.0, pitch_hz=100.0),
            ProsodyPoint(time=5.0, pitch_hz=300.0),
        ])
        signals = extract_prosody_changes(f)
        assert len(signals) >= 1


class TestExtractChapterMarkers:
    def test_none_structure_returns_empty(self):
        assert extract_chapter_markers(None) == []

    def test_no_segments_returns_empty(self):
        s = StructureLayer()
        assert extract_chapter_markers(s) == []

    def test_chapter_marker_detected(self):
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="chapter", label="Intro"),
            SegmentStructure(segment_index=1, start=10.0, end=20.0, segment_type="scene"),
        ])
        signals = extract_chapter_markers(s)
        assert len(signals) == 1
        assert signals[0].signal_type == "chapter_marker"
        assert signals[0].strength > 0.9

    def test_section_marker_detected(self):
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="section", label="Part 1"),
        ])
        signals = extract_chapter_markers(s)
        assert len(signals) == 1

    def test_scene_type_not_included(self):
        s = StructureLayer(segments=[
            SegmentStructure(segment_index=0, start=0.0, end=10.0, segment_type="scene"),
        ])
        assert extract_chapter_markers(s) == []


class TestExtractAllSignals:
    def test_empty_brain_returns_all_empty(self):
        brain = VideoBrain(video_id="v1")
        result = extract_all_signals(brain)
        assert set(result.keys()) == {
            "semantic_shift", "speaker_change", "pause",
            "scene_cut", "segment_boundary", "prosody_change",
            "chapter_marker",
        }
        for v in result.values():
            assert v == []

    def test_aggregates_all_signals(self):
        brain = VideoBrain(video_id="v1")
        brain.transcript = TranscriptLayer(
            full_text="Hello and welcome to the show",
            segments=[
                TranscriptSegment(text="Hello and welcome", start=0.0, end=5.0, speaker="Alice"),
                TranscriptSegment(text="Thank you for having me", start=5.0, end=10.0, speaker="Bob"),
            ],
        )
        brain.features = FeatureLayer(analysis_status="completed", audio_events=[
            AudioEvent(event_type="silence", start=3.0, end=6.0),
        ])
        brain.structure = StructureLayer(segments=[
            SegmentStructure(
                segment_index=0, start=0.0, end=10.0, segment_type="chapter", label="Intro",
                scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
            ),
        ])
        result = extract_all_signals(brain)
        assert len(result["semantic_shift"]) >= 1
        assert len(result["speaker_change"]) >= 1
        assert len(result["pause"]) >= 1
        assert len(result["scene_cut"]) >= 1
        assert result["segment_boundary"] == []
        assert len(result["chapter_marker"]) >= 1
