"""Deterministic tests for rendering-task caption provenance wiring."""

from __future__ import annotations

from types import SimpleNamespace

from orchestration.tasks import rendering
from services.video_rendering_engine.contracts.export_profile import TIKTOK_PROFILE
from services.video_intelligence_graph.models import (
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
)


def _transcript() -> TranscriptLayer:
    return TranscriptLayer(
        segments=[
            TranscriptSegment(
                text="Hello world.",
                start=10.0,
                end=11.0,
                words=[
                    TranscriptWord(
                        word="Hello", start=10.0, end=10.5, confidence=0.9
                    ),
                    TranscriptWord(
                        word="world.", start=10.5, end=11.0, confidence=0.9
                    ),
                ],
                confidence=0.9,
            )
        ]
    )


def _record(**overrides):
    values = {
        "clip_id": "clip_1",
        "edits_json": "{}",
        "caption_text": None,
        "transcript_excerpt": "Hello world.",
        "caption_style": "tiktok",
        "start_time": 10.0,
        "end_time": 12.0,
        "engagement_score": 0.8,
        "rank": 1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_editable_clip_uses_word_timed_caption_events():
    clip = rendering._editable_clip_from_record(
        _record(),
        "video_1",
        TIKTOK_PROFILE,
        transcript=_transcript(),
    )
    # Untouched clips render from a caption document built from the transcript
    # words (the same thing the caption editor previews), timed per word.
    assert clip.subtitle_overrides is not None
    assert clip.subtitle_overrides.caption_timing_source == "caption_document"
    doc = clip.subtitle_overrides.caption_document
    assert [(t["text"], t["start"], t["end"]) for t in doc["tokens"]] == [("Hello", 0.0, 0.5), ("world.", 0.5, 1.0)]
    assert [c["start"] for c in doc["cues"]] == [0.0] and doc["cues"][-1]["end"] == 1.0


def test_edited_caption_text_does_not_claim_word_timing():
    clip = rendering._editable_clip_from_record(
        _record(caption_text="My custom caption"),
        "video_1",
        TIKTOK_PROFILE,
        transcript=_transcript(),
    )
    assert clip.subtitle_overrides is not None
    assert clip.subtitle_overrides.caption_timing_source == "text_estimate"
    assert clip.subtitle_overrides.events == []
    assert any(
        "Edited caption text is not word-timed" in item
        for item in clip.subtitle_overrides.caption_warnings
    )


def test_missing_transcript_exposes_estimated_fallback():
    clip = rendering._editable_clip_from_record(
        _record(),
        "video_1",
        TIKTOK_PROFILE,
        transcript=None,
    )
    assert clip.subtitle_overrides is not None
    assert clip.subtitle_overrides.caption_timing_source == "text_estimate"
    assert clip.subtitle_overrides.events == []
    assert any(
        "Word timings are unavailable" in item
        for item in clip.subtitle_overrides.caption_warnings
    )


def test_disabled_caption_style_has_no_caption_events():
    clip = rendering._editable_clip_from_record(
        _record(caption_style="none"),
        "video_1",
        TIKTOK_PROFILE,
        transcript=_transcript(),
    )
    assert clip.subtitle_overrides is None


def test_load_render_transcript_uses_artifact_fallback(monkeypatch, tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(_transcript().model_dump_json(), encoding="utf-8")

    class FakeService:
        def __init__(self, repo=None):
            self.repo = repo

        def load_transcript(self, video_id):
            return None

    monkeypatch.setattr(rendering, "VideoIntelligenceGraphService", FakeService)
    loaded = rendering._load_render_transcript(
        "video_1",
        [
            SimpleNamespace(
                artifact_type="transcript_json",
                file_path=str(path),
            )
        ],
    )
    assert loaded is not None
    assert loaded.segments[0].words[0].word == "Hello"


def test_load_render_transcript_returns_none_when_unavailable(monkeypatch):
    class FakeService:
        def __init__(self, repo=None):
            self.repo = repo

        def load_transcript(self, video_id):
            return None

    monkeypatch.setattr(rendering, "VideoIntelligenceGraphService", FakeService)
    assert rendering._load_render_transcript("video_1", []) is None
