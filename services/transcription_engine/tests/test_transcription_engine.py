"""
tests/test_transcription_engine.py

Unit tests for transcription_engine.
All tests are isolated — no real faster-whisper calls, no network, no disk I/O.

Run:
    pytest services/transcription_engine/tests/ -v
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
import pytest


# ── Timestamp Utils ────────────────────────────────────────────────────────────

class TestTimestampUtils:

    def test_seconds_to_srt_zero(self):
        from services.transcription_engine.utils.timestamp_utils import seconds_to_srt_timecode
        assert seconds_to_srt_timecode(0.0) == "00:00:00,000"

    def test_seconds_to_srt_minutes(self):
        from services.transcription_engine.utils.timestamp_utils import seconds_to_srt_timecode
        assert seconds_to_srt_timecode(125.456) == "00:02:05,456"

    def test_seconds_to_srt_hours(self):
        from services.transcription_engine.utils.timestamp_utils import seconds_to_srt_timecode
        assert seconds_to_srt_timecode(3661.0) == "01:01:01,000"

    def test_seconds_to_srt_negative_clamped(self):
        from services.transcription_engine.utils.timestamp_utils import seconds_to_srt_timecode
        assert seconds_to_srt_timecode(-1.0) == "00:00:00,000"

    def test_seconds_to_vtt(self):
        from services.transcription_engine.utils.timestamp_utils import seconds_to_vtt_timecode
        assert seconds_to_vtt_timecode(125.456) == "00:02:05.456"
        # VTT uses '.' not ','
        assert "." in seconds_to_vtt_timecode(1.0)
        assert "," not in seconds_to_vtt_timecode(1.0)

    def test_srt_roundtrip(self):
        from services.transcription_engine.utils.timestamp_utils import (
            seconds_to_srt_timecode, srt_timecode_to_seconds
        )
        for t in [0.0, 1.5, 125.456, 3661.0]:
            assert srt_timecode_to_seconds(seconds_to_srt_timecode(t)) == pytest.approx(t, abs=0.001)

    def test_align_segment_timestamps_swap(self):
        from services.transcription_engine.utils.timestamp_utils import align_segment_timestamps
        # end < start should be corrected
        start, end = align_segment_timestamps(5.0, 3.0, 100.0)
        assert end > start

    def test_align_segment_timestamps_clamps_to_duration(self):
        from services.transcription_engine.utils.timestamp_utils import align_segment_timestamps
        start, end = align_segment_timestamps(95.0, 110.0, 100.0)
        assert end <= 100.0

    def test_compute_progress(self):
        from services.transcription_engine.utils.timestamp_utils import compute_progress
        assert compute_progress(0.0, 100.0) == pytest.approx(0.0)
        assert compute_progress(50.0, 100.0) == pytest.approx(0.5)
        assert compute_progress(100.0, 100.0) == pytest.approx(1.0)
        assert compute_progress(120.0, 100.0) == pytest.approx(1.0)  # clamped

    def test_chunk_timestamps(self):
        from services.transcription_engine.utils.timestamp_utils import chunk_timestamps
        chunks = chunk_timestamps(95.0, 30.0)
        assert chunks[0] == (0.0, 30.0)
        assert chunks[-1] == (90.0, 95.0)
        assert all(e > s for s, e in chunks)


# ── Contracts ──────────────────────────────────────────────────────────────────

class TestTranscriptContracts:

    def test_deterministic_transcript_id(self):
        from services.transcription_engine.contracts.transcript_contracts import make_transcript_id
        id1 = make_transcript_id("video-abc", "base")
        id2 = make_transcript_id("video-abc", "base")
        assert id1 == id2

    def test_different_model_different_transcript_id(self):
        from services.transcription_engine.contracts.transcript_contracts import make_transcript_id
        id1 = make_transcript_id("video-abc", "base")
        id2 = make_transcript_id("video-abc", "large-v3")
        assert id1 != id2

    def test_deterministic_segment_id(self):
        from services.transcription_engine.contracts.transcript_contracts import make_segment_id
        s1 = make_segment_id("video-abc", 0)
        s2 = make_segment_id("video-abc", 0)
        assert s1 == s2

    def test_different_index_different_segment_id(self):
        from services.transcription_engine.contracts.transcript_contracts import make_segment_id
        assert make_segment_id("video-abc", 0) != make_segment_id("video-abc", 1)

    def test_transcript_word_validation(self):
        from services.transcription_engine.contracts.transcript_contracts import TranscriptWord
        w = TranscriptWord(word="hello", start=1.0, end=1.5, confidence=0.95)
        assert w.duration == pytest.approx(0.5)
        assert w.normalised == "hello"

    def test_word_end_before_start_raises(self):
        from services.transcription_engine.contracts.transcript_contracts import TranscriptWord
        with pytest.raises(Exception):
            TranscriptWord(word="bad", start=2.0, end=1.0)

    def test_segment_properties(self):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptSegment, TranscriptWord
        )
        words = [
            TranscriptWord(word="Hello", start=0.0, end=0.5),
            TranscriptWord(word="world", start=0.5, end=1.0),
        ]
        seg = TranscriptSegment(
            segment_id="test123",
            index=0,
            start=0.0,
            end=1.0,
            text="Hello world",
            words=words,
        )
        assert seg.duration == pytest.approx(1.0)
        assert seg.word_count == 2
        assert seg.words_per_second == pytest.approx(2.0)
        assert seg.text_normalised == "Hello world"

    def test_transcript_result_full_text(self):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )
        segs = [
            TranscriptSegment(segment_id="s1", index=0, start=0.0, end=1.0, text="Hello"),
            TranscriptSegment(segment_id="s2", index=1, start=1.0, end=2.0, text="world"),
        ]
        result = TranscriptResult(
            transcript_id="t1",
            video_id="v1",
            duration_seconds=2.0,
            language="en",
            model_name="base",
            segments=segs,
        )
        assert result.full_text == "Hello world"
        assert result.segment_count == 2

    def test_get_segment_at_timestamp(self):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )
        segs = [
            TranscriptSegment(segment_id="s1", index=0, start=0.0, end=5.0, text="First"),
            TranscriptSegment(segment_id="s2", index=1, start=5.0, end=10.0, text="Second"),
        ]
        result = TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base", segments=segs,
        )
        assert result.get_segment_at(2.5).text == "First"
        assert result.get_segment_at(7.0).text == "Second"
        assert result.get_segment_at(15.0) is None

    def test_pipeline_dict_json_serialisable(self):
        import json
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult
        )
        result = TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=60.0,
            language="en", model_name="base",
        )
        serialised = json.dumps(result.to_pipeline_dict())
        assert "transcript_id" in serialised

    def test_schema_version_present(self):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, SCHEMA_VERSION
        )
        result = TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base",
        )
        assert result.schema_version == SCHEMA_VERSION


# ── Segment Processor ──────────────────────────────────────────────────────────

class TestSegmentProcessor:

    def _make_raw_segment(self, text="Hello world", start=0.0, end=2.0,
                          avg_logprob=-0.1, words=None):
        seg = MagicMock()
        seg.text = text
        seg.start = start
        seg.end = end
        seg.avg_logprob = avg_logprob
        seg.words = words or []
        return seg

    def test_process_valid_segment(self):
        from services.transcription_engine.transcription.segment_processor import process_segment
        raw = self._make_raw_segment()
        result = process_segment(raw, "vid-1", 0, 100.0)
        assert result is not None
        assert result.text == "Hello world"
        assert result.index == 0
        assert result.start == pytest.approx(0.0)
        assert result.end == pytest.approx(2.0)

    def test_empty_text_returns_none(self):
        from services.transcription_engine.transcription.segment_processor import process_segment
        raw = self._make_raw_segment(text="   ")
        result = process_segment(raw, "vid-1", 0, 100.0)
        assert result is None

    def test_too_short_segment_skipped(self):
        from services.transcription_engine.transcription.segment_processor import process_segment
        raw = self._make_raw_segment(start=0.0, end=0.01)
        result = process_segment(raw, "vid-1", 0, 100.0, min_segment_duration=0.1)
        assert result is None

    def test_segment_id_is_deterministic(self):
        from services.transcription_engine.transcription.segment_processor import process_segment
        raw = self._make_raw_segment()
        s1 = process_segment(raw, "vid-1", 0, 100.0)
        s2 = process_segment(raw, "vid-1", 0, 100.0)
        assert s1.segment_id == s2.segment_id

    def test_text_normalised(self):
        from services.transcription_engine.transcription.segment_processor import normalise_text
        assert normalise_text("  hello   world  ") == "hello world"
        assert normalise_text("café") == "café"

    def test_streaming_processes_all_segments(self):
        from services.transcription_engine.transcription.segment_processor import (
            process_segments_streaming
        )
        from services.transcription_engine.events.pipeline_events import EventBus

        raws = [
            self._make_raw_segment(f"Segment {i}", start=float(i), end=float(i+1))
            for i in range(5)
        ]
        bus = EventBus()
        events = []
        bus.subscribe_all(events.append)

        segments = process_segments_streaming(
            iter(raws), "vid-1", 10.0, event_bus=bus
        )
        assert len(segments) == 5
        # All indices should be sequential
        assert [s.index for s in segments] == list(range(5))


# ── Exceptions ────────────────────────────────────────────────────────────────

class TestExceptions:

    def test_recoverable_flags(self):
        from services.transcription_engine.exceptions.transcription_errors import (
            EmptyAudioError, TranscriptionTimeoutError, InterruptedTranscriptionError,
            ModelLoadError
        )
        assert EmptyAudioError("test").recoverable is True
        assert TranscriptionTimeoutError("test").recoverable is True
        assert InterruptedTranscriptionError("test").recoverable is True
        assert ModelLoadError("test").recoverable is False

    def test_inheritance(self):
        from services.transcription_engine.exceptions.transcription_errors import (
            TranscriptionError, ModelLoadError, SRTGenerationError, TranscriptFormattingError
        )
        assert issubclass(ModelLoadError, TranscriptionError)
        assert issubclass(SRTGenerationError, TranscriptFormattingError)
        assert issubclass(TranscriptFormattingError, TranscriptionError)


# ── SRT Generation ─────────────────────────────────────────────────────────────

class TestSRTGeneration:

    def _make_transcript(self, segments=None):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )
        if segments is None:
            segments = [
                TranscriptSegment(
                    segment_id="s1", index=0, start=0.52, end=3.44,
                    text="Did you know octopuses have three hearts?"
                ),
                TranscriptSegment(
                    segment_id="s2", index=1, start=3.5, end=6.0,
                    text="Each one pumps blood in a different direction."
                ),
            ]
        return TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base", segments=segments,
        )

    def test_srt_cue_numbering(self):
        from services.transcription_engine.formatting.srt_generator import generate_srt
        srt = generate_srt(self._make_transcript())
        assert "1\n" in srt
        assert "2\n" in srt

    def test_srt_timecode_format(self):
        from services.transcription_engine.formatting.srt_generator import generate_srt
        srt = generate_srt(self._make_transcript())
        assert "00:00:00,520 --> 00:00:03,440" in srt

    def test_empty_transcript_returns_empty_string(self):
        from services.transcription_engine.formatting.srt_generator import generate_srt
        t = self._make_transcript(segments=[])
        assert generate_srt(t) == ""

    def test_srt_contains_text(self):
        from services.transcription_engine.formatting.srt_generator import generate_srt
        srt = generate_srt(self._make_transcript())
        assert "octopuses" in srt

    def test_srt_save_creates_file(self, tmp_path):
        from services.transcription_engine.formatting.srt_generator import save_srt
        t = self._make_transcript()
        out = tmp_path / "test.srt"
        result = save_srt(t, out)
        assert result.exists()
        content = result.read_text()
        assert "00:00:00,520" in content


# ── VTT Generation ─────────────────────────────────────────────────────────────

class TestVTTGeneration:

    def _make_transcript(self):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )
        return TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base",
            segments=[
                TranscriptSegment(
                    segment_id="s1", index=0, start=1.0, end=3.0, text="Hello world"
                )
            ],
        )

    def test_vtt_starts_with_webvtt(self):
        from services.transcription_engine.formatting.vtt_generator import generate_vtt
        vtt = generate_vtt(self._make_transcript())
        assert vtt.startswith("WEBVTT")

    def test_vtt_uses_dot_separator(self):
        from services.transcription_engine.formatting.vtt_generator import generate_vtt
        vtt = generate_vtt(self._make_transcript())
        assert "00:00:01.000" in vtt
        assert "00:00:01,000" not in vtt

    def test_empty_transcript_returns_header_only(self):
        from services.transcription_engine.formatting.vtt_generator import generate_vtt
        from services.transcription_engine.contracts.transcript_contracts import TranscriptResult
        t = TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base",
        )
        vtt = generate_vtt(t)
        assert vtt.strip() == "WEBVTT"


# ── EventBus ───────────────────────────────────────────────────────────────────

class TestEventBus:

    def test_subscribe_and_emit(self):
        from services.transcription_engine.events.pipeline_events import (
            EventBus, EventType, TranscriptionStartedEvent
        )
        bus = EventBus()
        received = []
        bus.subscribe(EventType.TRANSCRIPTION_STARTED, received.append)

        event = TranscriptionStartedEvent(
            video_id="v1", audio_path="/tmp/a.wav",
            duration_seconds=60.0, model_name="base"
        )
        bus.emit(event)
        assert len(received) == 1
        assert received[0].video_id == "v1"

    def test_subscribe_all(self):
        from services.transcription_engine.events.pipeline_events import (
            EventBus, TranscriptionStartedEvent, TranscriptionCompletedEvent
        )
        bus = EventBus()
        received = []
        bus.subscribe_all(received.append)

        bus.emit(TranscriptionStartedEvent(
            video_id="v1", audio_path="/a.wav", duration_seconds=10.0, model_name="base"
        ))
        bus.emit(TranscriptionCompletedEvent(
            video_id="v1", transcript_id="t1", segment_count=5,
            word_count=50, language="en", duration_seconds=10.0,
            transcription_duration_seconds=3.0,
        ))
        assert len(received) == 2

    def test_handler_exception_does_not_crash_pipeline(self):
        from services.transcription_engine.events.pipeline_events import (
            EventBus, EventType, TranscriptionStartedEvent
        )
        bus = EventBus()

        def bad_handler(e):
            raise RuntimeError("handler error")

        bus.subscribe(EventType.TRANSCRIPTION_STARTED, bad_handler)
        # Should NOT raise
        bus.emit(TranscriptionStartedEvent(
            video_id="v1", audio_path="/a.wav", duration_seconds=10.0, model_name="base"
        ))

    def test_unsubscribe(self):
        from services.transcription_engine.events.pipeline_events import (
            EventBus, EventType, TranscriptionStartedEvent
        )
        bus = EventBus()
        received = []
        handler = received.append
        bus.subscribe(EventType.TRANSCRIPTION_STARTED, handler)
        bus.unsubscribe(EventType.TRANSCRIPTION_STARTED, handler)
        bus.emit(TranscriptionStartedEvent(
            video_id="v1", audio_path="/a.wav", duration_seconds=10.0, model_name="base"
        ))
        assert len(received) == 0

    def test_event_to_dict_serialisable(self):
        import json
        from services.transcription_engine.events.pipeline_events import TranscriptionStartedEvent
        event = TranscriptionStartedEvent(
            video_id="v1", audio_path="/a.wav", duration_seconds=60.0, model_name="base"
        )
        d = event.to_dict()
        serialised = json.dumps(d)
        assert "video_id" in serialised


# ── JSON Export ─────────────────────────────────────────────────────────────────

class TestJSONExport:

    def _make_transcript(self, segments=None):
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )
        if segments is None:
            segments = [
                TranscriptSegment(
                    segment_id="s1", index=0, start=0.5, end=3.0,
                    text="Hello world this is a test",
                ),
            ]
        return TranscriptResult(
            transcript_id="t1", video_id="v1", duration_seconds=10.0,
            language="en", model_name="base", segments=segments,
        )

    def test_to_json_string_is_valid(self):
        import json
        from services.transcription_engine.formatting.transcript_formatter import (
            to_json_string
        )
        t = self._make_transcript()
        raw = to_json_string(t)
        parsed = json.loads(raw)
        assert parsed["transcript_id"] == "t1"
        assert parsed["video_id"] == "v1"
        assert parsed["language"] == "en"
        assert len(parsed["segments"]) == 1

    def test_to_json_string_deterministic(self):
        from services.transcription_engine.formatting.transcript_formatter import (
            to_json_string
        )
        t = self._make_transcript()
        assert to_json_string(t) == to_json_string(t)

    def test_save_json_writes_valid_file(self, tmp_path):
        from services.transcription_engine.formatting.transcript_formatter import save_json
        t = self._make_transcript()
        out = tmp_path / "transcript.json"
        result = save_json(t, out)
        assert result.exists()
        content = result.read_text(encoding="utf-8")
        import json
        parsed = json.loads(content)
        assert parsed["transcript_id"] == "t1"
        assert parsed["segments"][0]["text"] == "Hello world this is a test"

    def test_save_json_creates_parent_dirs(self, tmp_path):
        from services.transcription_engine.formatting.transcript_formatter import save_json
        t = self._make_transcript()
        deep = tmp_path / "a" / "b" / "c" / "out.json"
        result = save_json(t, deep)
        assert result.exists()
        assert result.parent.exists()

    def test_save_srt_creates_parent_dirs(self, tmp_path):
        from services.transcription_engine.formatting.srt_generator import save_srt
        t = self._make_transcript()
        deep = tmp_path / "a" / "b" / "c" / "out.srt"
        result = save_srt(t, deep)
        assert result.exists()

    def test_save_vtt_creates_parent_dirs(self, tmp_path):
        from services.transcription_engine.formatting.vtt_generator import save_vtt
        t = self._make_transcript()
        deep = tmp_path / "a" / "b" / "c" / "out.vtt"
        result = save_vtt(t, deep)
        assert result.exists()

    def test_load_json_roundtrip(self, tmp_path):
        from services.transcription_engine.formatting.transcript_formatter import (
            save_json, load_json
        )
        t = self._make_transcript()
        out = tmp_path / "roundtrip.json"
        save_json(t, out)
        loaded = load_json(out)
        assert loaded.transcript_id == "t1"
        assert loaded.segments[0].text == "Hello world this is a test"

    def test_entrypoint_export_no_name_shadow(self, tmp_path):
        """
        CRITICAL: Verify that the boolean flag names in _write_outputs
        do NOT shadow the imported function names save_json/save_srt/save_vtt.
        This test reproduces the 'bool' object is not callable bug scenario.
        """
        from services.transcription_engine.entrypoint import _write_outputs
        from services.transcription_engine.config import TranscriptionConfig

        t = self._make_transcript()
        config = TranscriptionConfig()
        config.TRANSCRIPT_DIR = tmp_path

        # This must NOT raise 'bool' object is not callable
        _write_outputs(
            transcript=t,
            config=config,
            save_json_file=True,
            save_srt_file=True,
            save_vtt_file=True,
        )

        assert (tmp_path / "v1.json").exists()
        assert (tmp_path / "v1.srt").exists()
        assert (tmp_path / "v1.vtt").exists()

    def test_entrypoint_export_skips_when_flag_false(self, tmp_path):
        from services.transcription_engine.entrypoint import _write_outputs
        from services.transcription_engine.config import TranscriptionConfig

        t = self._make_transcript()
        config = TranscriptionConfig()
        config.TRANSCRIPT_DIR = tmp_path

        _write_outputs(t, config, save_json_file=False, save_srt_file=False, save_vtt_file=False)

        assert not (tmp_path / "v1.json").exists()
        assert not (tmp_path / "v1.srt").exists()
        assert not (tmp_path / "v1.vtt").exists()


# ── Entrypoint integration (fully mocked) ──────────────────────────────────────

class TestEntrypoint:

    def _make_media_obj(self, video_id="vid-123", status="ready",
                        has_audio=True, tmp_path=None):
        media = MagicMock()
        media.video_id = video_id
        media.status = status
        media.duration_seconds = 60.0
        media.title = "Test Video"
        media.source_url = "https://youtube.com/watch?v=test"
        media.error_message = None

        if tmp_path:
            audio_file = tmp_path / "audio.wav"
            audio_file.write_bytes(b"\x00" * 50000)  # fake WAV > 4KB
            media.local_audio_path = str(audio_file)
            video_file = tmp_path / "video.mp4"
            video_file.write_bytes(b"\x00" * 100)
            media.local_video_path = str(video_file)
        else:
            media.local_audio_path = None if not has_audio else "/fake/audio.wav"
            media.local_video_path = "/fake/video.mp4"

        return media

    def test_failed_media_object_returns_failure(self):
        from services.transcription_engine.entrypoint import transcribe
        media = self._make_media_obj(status="failed")
        result = transcribe(media)
        assert result.success is False
        assert result.error is not None

    def test_success_returns_transcript(self, tmp_path):
        from services.transcription_engine.entrypoint import transcribe
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult, TranscriptSegment
        )

        media = self._make_media_obj(tmp_path=tmp_path)

        fake_segment = MagicMock()
        fake_segment.text = "Did you know octopuses have three hearts?"
        fake_segment.start = 0.5
        fake_segment.end = 3.5
        fake_segment.avg_logprob = -0.1
        fake_segment.words = []

        fake_info = MagicMock()
        fake_info.language = "en"
        fake_info.language_probability = 0.99

        fake_model = MagicMock()
        fake_model.transcribe.return_value = (iter([fake_segment]), fake_info)

        fake_handle = MagicMock()
        fake_handle.model = fake_model
        fake_handle.model_name = "base"
        fake_handle.device = "cpu"
        fake_handle.compute_type = "int8"

        with patch(
            "services.transcription_engine.transcription.transcriber.get_model",
            return_value=fake_handle
        ), patch(
            "services.transcription_engine.entrypoint.save_json"
        ), patch(
            "services.transcription_engine.entrypoint.save_srt"
        ), patch(
            "services.transcription_engine.entrypoint.save_vtt"
        ):
            result = transcribe(media, save_json_file=False,
                                save_srt_file=False, save_vtt_file=False)

        assert result.success is True
        assert result.result is not None
        assert result.result.segment_count == 1
        assert "octopuses" in result.result.full_text
        assert result.result.language == "en"
