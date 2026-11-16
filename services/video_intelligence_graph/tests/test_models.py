"""
tests/test_models.py

Unit tests for the Video Intelligence Graph Pydantic models.
"""

from __future__ import annotations

from services.video_intelligence_graph.models import (
    AudioEvent,
    CandidateLayer,
    ClipCandidateV2,
    FeatureLayer,
    GraphMetadata,
    OutputLayer,
    ProsodyPoint,
    SceneCut,
    SegmentStructure,
    StructureLayer,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
    VideoBrain,
)


class TestTimeRange:

    def test_duration(self):
        tr = TimeRange(start=10.0, end=25.5)
        assert tr.duration == 15.5

    def test_zero_duration(self):
        tr = TimeRange(start=5.0, end=5.0)
        assert tr.duration == 0.0


class TestGraphMetadata:

    def test_default_schema_version(self):
        m = GraphMetadata(video_id="abc123")
        assert m.schema_version == 1
        assert m.source_type == "youtube"

    def test_ingested_at_is_set(self):
        m = GraphMetadata(video_id="abc123")
        assert m.ingested_at is not None


class TestTranscriptLayer:

    def test_empty_defaults(self):
        t = TranscriptLayer()
        assert t.segments == []
        assert t.full_text == ""
        assert t.word_count == 0

    def test_with_segment(self):
        seg = TranscriptSegment(
            text="Hello world",
            start=0.0,
            end=2.0,
            words=[
                TranscriptWord(word="Hello", start=0.0, end=1.0, confidence=0.95),
                TranscriptWord(word="world", start=1.0, end=2.0, confidence=0.90),
            ],
        )
        t = TranscriptLayer(segments=[seg], full_text="Hello world", word_count=2)
        assert len(t.segments) == 1
        assert t.segments[0].words[0].word == "Hello"
        assert t.word_count == 2


class TestFeatureLayer:

    def test_defaults(self):
        f = FeatureLayer()
        assert f.prosody == []
        assert f.audio_events == []
        assert f.total_audio_events == 0

    def test_with_prosody_and_events(self):
        f = FeatureLayer(
            prosody=[ProsodyPoint(time=1.0, energy_db=-20.0)],
            audio_events=[AudioEvent(event_type="music", start=0.0, end=10.0)],
            average_energy_db=-18.5,
            total_audio_events=1,
        )
        assert len(f.prosody) == 1
        assert f.prosody[0].energy_db == -20.0
        assert f.audio_events[0].event_type == "music"
        assert f.total_audio_events == 1

    def test_only_completed_or_partial_analysis_is_usable(self):
        for status in ("completed", "partial"):
            assert FeatureLayer(analysis_status=status).has_usable_analysis
        for status in ("not_run", "failed", "unavailable"):
            assert not FeatureLayer(analysis_status=status).has_usable_analysis


class TestStructureLayer:

    def test_defaults(self):
        s = StructureLayer()
        assert s.segments == []
        assert s.total_scene_cuts == 0

    def test_with_segments(self):
        s = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0,
                    start=0.0,
                    end=30.0,
                    scene_cuts=[SceneCut(time=15.0, cut_type="hard")],
                ),
            ],
            total_scene_cuts=1,
            total_segments=1,
        )
        assert len(s.segments) == 1
        assert s.segments[0].scene_cuts[0].time == 15.0


class TestClipCandidateV2:

    def test_v2_fields_default(self):
        c = ClipCandidateV2(
            clip_id="c1",
            video_id="v1",
            start_time=0.0,
            end_time=10.0,
        )
        assert c.confidence == 0.0
        assert c.signals == {}
        assert c.reasoning_trace is None
        assert c.critique is None
        assert c.platform_fit == {}
        assert c.human_review is None
        assert c.duration == 10.0

    def test_v2_fields_populated(self):
        c = ClipCandidateV2(
            clip_id="c2",
            video_id="v1",
            start_time=5.0,
            end_time=15.0,
            engagement_score=0.85,
            confidence=0.90,
            signals={"energy": 0.7, "keyword": 0.8},
            reasoning_trace="high energy + keyword match",
            critique="good hook, trim end",
            platform_fit={"tiktok": 0.9, "youtube": 0.6},
            human_review={"reviewed_by": "user1", "status": "approved"},
        )
        assert c.confidence == 0.90
        assert c.signals["energy"] == 0.7
        assert c.human_review["status"] == "approved"


class TestOutputLayer:

    def test_defaults(self):
        o = OutputLayer()
        assert o.ranked_clips == []
        assert o.total_ranked == 0
        assert o.ranking_strategy == "default"

    def test_with_ranked_clips(self):
        clips = [
            ClipCandidateV2(clip_id="c1", video_id="v1", start_time=0.0, end_time=5.0),
            ClipCandidateV2(clip_id="c2", video_id="v1", start_time=5.0, end_time=10.0),
        ]
        o = OutputLayer(
            ranked_clips=clips,
            total_ranked=2,
            total_duration_seconds=10.0,
            ranking_strategy="engagement_first",
        )
        assert len(o.ranked_clips) == 2
        assert o.total_ranked == 2


class TestVideoBrain:

    def test_assemble_empty(self):
        brain = VideoBrain.assemble(video_id="vid_001")
        assert brain.video_id == "vid_001"
        assert brain.metadata is None
        assert brain.transcript is None
        assert brain.populated_layers == []
        assert brain.is_complete is False

    def test_assemble_partial(self):
        meta = GraphMetadata(video_id="vid_001")
        brain = VideoBrain.assemble(video_id="vid_001", metadata=meta)
        assert brain.metadata is not None
        assert brain.transcript is None
        assert brain.populated_layers == ["metadata"]
        assert brain.is_complete is False

    def test_assemble_complete(self):
        meta = GraphMetadata(video_id="vid_001")
        t = TranscriptLayer()
        f = FeatureLayer()
        s = StructureLayer()
        c = CandidateLayer()
        o = OutputLayer()
        brain = VideoBrain.assemble(
            video_id="vid_001",
            metadata=meta, transcript=t, features=f,
            structure=s, candidates=c, output=o,
        )
        assert brain.is_complete is True
        assert len(brain.populated_layers) == 6
