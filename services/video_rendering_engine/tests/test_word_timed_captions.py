"""Deterministic tests for word-timed caption generation and fallback."""

from __future__ import annotations

import re
from types import SimpleNamespace

from infrastructure.config import default_infra_config as cfg
from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
    SubtitleEvent,
    SubtitleOverride,
)
from services.video_rendering_engine.contracts.export_profile import (
    TIKTOK_PROFILE,
)
from services.video_rendering_engine.rendering.orchestrator import (
    RenderOrchestrator,
    RenderResult,
    _normalize_caption_events,
)
from services.video_rendering_engine.subtitle.word_timing import (
    build_word_timed_caption_events,
)
from services.video_intelligence_graph.models import (
    TranscriptLayer,
    TranscriptSegment,
    TranscriptWord,
)


def _transcript(words: list[tuple[str, float, float]]) -> TranscriptLayer:
    return TranscriptLayer(
        segments=[
            TranscriptSegment(
                text=" ".join(word for word, _, _ in words),
                start=words[0][1] if words else 0.0,
                end=words[-1][2] if words else 0.0,
                words=[
                    TranscriptWord(
                        word=text,
                        start=start,
                        end=end,
                        confidence=0.9,
                    )
                    for text, start, end in words
                ],
            )
        ]
    )


def _clip(
    *,
    duration: float = 10.0,
    text: str = "Hello world.",
    events: list[SubtitleEvent] | None = None,
    timing_source: str = "text_estimate",
    warnings: list[str] | None = None,
) -> EditableClip:
    return EditableClip(
        clip_id="clip_1",
        video_id="video_1",
        start_time=0.0,
        end_time=duration,
        transcript_excerpt=text,
        subtitle_overrides=SubtitleOverride(
            text=text,
            style_name="tiktok",
            events=events or [],
            caption_timing_source=timing_source,
            caption_warnings=warnings or [],
        ),
    )


def _ass_events(path: str) -> list[tuple[float, float, str]]:
    text = open(path, encoding="utf-8").read()
    events: list[tuple[float, float, str]] = []
    for line in text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        match = re.match(
            r"Dialogue:\s*[^,]*,\s*([^,]+),\s*([^,]+),(.*)$",
            line,
        )
        assert match is not None
        start = _ass_timestamp(match.group(1))
        end = _ass_timestamp(match.group(2))
        events.append((start, end, match.group(3).split(",", 6)[-1]))
    return events


def _ass_timestamp(value: str) -> float:
    hours, minutes, seconds = value.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def test_word_timed_events_clamp_words_crossing_clip_edges():
    transcript = _transcript(
        [
            ("Hello", 9.6, 10.2),
            ("world.", 10.2, 10.8),
            ("Again", 11.0, 11.5),
        ]
    )
    result = build_word_timed_caption_events(transcript, 10.0, 11.2)
    assert result.timing_source == "word_timestamps"
    assert result.word_count == 3
    assert [(event.start, event.end, event.text) for event in result.events] == [
        (0.0, 0.8, "Hello world."),
        (1.0, 1.2, "Again"),
    ]
    assert all(
        0.0 <= event.start < event.end <= 1.2 for event in result.events
    )


def test_word_timed_events_skip_invalid_timestamps_without_fabricating():
    transcript = SimpleNamespace(
        segments=[
            SimpleNamespace(
                words=[
                    SimpleNamespace(word="bad", start=10.0, end=9.0),
                    SimpleNamespace(word="nan", start=float("nan"), end=10.5),
                    SimpleNamespace(word="outside", start=20.0, end=21.0),
                ]
            )
        ]
    )
    result = build_word_timed_caption_events(transcript, 10.0, 12.0)
    assert result.events == []
    assert result.timing_source == "none"
    assert result.word_count == 0
    assert any("invalid timestamps" in item for item in result.warnings)
    assert any("No valid transcript words overlap" in item for item in result.warnings)


def test_missing_transcript_reports_explicit_fallback():
    result = build_word_timed_caption_events(None, 10.0, 12.0)
    assert result.events == []
    assert result.timing_source == "none"
    assert any("Transcript layer is unavailable" in item for item in result.warnings)


def test_prepare_subtitles_uses_word_timed_events(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "RENDERED_DIR", tmp_path)
    events = [
        SubtitleEvent(start=0.2, end=1.4, text="Hello world."),
        SubtitleEvent(start=2.0, end=3.0, text="Again."),
    ]
    clip = _clip(
        duration=4.0,
        text="Hello world. Again.",
        events=events,
        timing_source="word_timestamps",
    )
    prep = RenderOrchestrator()._prepare_subtitles_with_evidence(
        clip, TIKTOK_PROFILE
    )
    assert prep.path is not None
    assert prep.timing_source == "word_timestamps"
    assert prep.event_count == 2
    ass = _ass_events(prep.path)
    assert len(ass) == 2
    assert all(0.0 <= start < end <= 4.0 for start, end, _ in ass)
    assert "Hello world." in ass[0][2]
    assert "Again." in ass[1][2]


def test_prepare_subtitles_falls_back_to_text_timing(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "RENDERED_DIR", tmp_path)
    clip = _clip(
        duration=6.0,
        text="Hello world. This is an estimated caption.",
        timing_source="word_timestamps",
    )
    prep = RenderOrchestrator()._prepare_subtitles_with_evidence(
        clip, TIKTOK_PROFILE
    )
    assert prep.path is not None
    assert prep.timing_source == "text_estimate"
    assert prep.event_count >= 1
    assert any(
        "Word-timed caption events were unavailable" in item
        for item in prep.warnings
    )
    ass = _ass_events(prep.path)
    assert all(0.0 <= start < end <= 6.0 for start, end, _ in ass)


def test_invalid_explicit_events_fall_back_and_are_explained(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "RENDERED_DIR", tmp_path)
    clip = _clip(
        duration=5.0,
        text="Fallback caption text.",
        events=[SubtitleEvent(start=20.0, end=30.0, text="Outside the clip")],
        timing_source="word_timestamps",
    )
    prep = RenderOrchestrator()._prepare_subtitles_with_evidence(
        clip, TIKTOK_PROFILE
    )
    assert prep.path is not None
    assert prep.timing_source == "text_estimate"
    assert any("invalid after clamping" in item for item in prep.warnings)


def test_normalize_caption_events_prevents_overlap():
    events = [
        SubtitleEvent(start=0.0, end=2.0, text="First"),
        SubtitleEvent(start=1.0, end=3.0, text="Second"),
    ]
    normalized, warnings = _normalize_caption_events(events, 4.0)
    assert normalized == [
        {"start": 0.0, "end": 2.0, "text": "First"},
        {"start": 2.0, "end": 3.0, "text": "Second"},
    ]
    assert any("clamped" in item for item in warnings)


def test_prepare_subtitles_compatibility_wrapper_returns_path(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "RENDERED_DIR", tmp_path)
    clip = _clip(duration=4.0, text="Compatibility caption.")
    path = RenderOrchestrator()._prepare_subtitles(clip, TIKTOK_PROFILE)
    assert path is not None
    assert path.endswith(".ass")


def test_render_result_exposes_caption_provenance():
    result = RenderResult(
        success=True,
        clip_id="clip_1",
        output_path="clip.mp4",
        caption_timing_source="word_timestamps",
        caption_event_count=4,
        caption_warnings=["Example warning"],
    )
    payload = result.to_dict()
    assert payload["caption_timing_source"] == "word_timestamps"
    assert payload["caption_event_count"] == 4
    assert payload["caption_warnings"] == ["Example warning"]
