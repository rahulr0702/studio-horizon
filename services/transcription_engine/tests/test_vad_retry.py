"""Regression tests: sung vocals must not vanish behind the VAD filter.

Reproduced on real music videos: with Silero VAD on, faster-whisper base
returned 0 segments for a 278 s pop song; with VAD off it returned the
lyrics. The pipeline then reported "no speech" and cut blind time windows.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from services.transcription_engine.entrypoint import transcribe
from services.transcription_engine.transcription.segment_processor import annotation_kind
from services.transcription_engine.transcription.transcriber import _classify_audio


def _seg(start, end, text, no_speech=0.1, logprob=-0.3):
    return SimpleNamespace(
        start=start, end=end, text=text, words=[],
        no_speech_prob=no_speech, avg_logprob=logprob,
    )


def _run(tmp_path, with_vad, without_vad, duration=120.0):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"\x00" * 50000)
    media = MagicMock(
        video_id="vid", status="ready", duration_seconds=duration, title="t",
        source_url=None, error_message=None, local_audio_path=str(audio),
        local_video_path=None,
    )
    info = SimpleNamespace(language="en", language_probability=0.9)
    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: (
        iter(with_vad if k["vad_filter"] else without_vad), info
    )
    handle = MagicMock(model=model, model_name="base", device="cpu", compute_type="int8")
    with patch(
        "services.transcription_engine.transcription.transcriber.get_model",
        return_value=handle,
    ):
        status = transcribe(media, save_json_file=False, save_srt_file=False, save_vtt_file=False)
    assert status.success, status.error
    return status.result, model


def test_vad_rejecting_vocals_triggers_a_no_vad_decode(tmp_path):
    lyrics = [_seg(18.0, 22.0, "Last Christmas I gave you my heart"),
              _seg(22.0, 27.0, "But the very next day you gave it away")] * 6
    result, model = _run(tmp_path, with_vad=[], without_vad=[_seg(17.0, 18.0, "Music")] + lyrics)

    assert model.transcribe.call_count == 2
    assert len(result.segments) == 12
    assert "Music" not in result.full_text  # annotation is evidence, not a caption
    detection = result.speech_detection
    assert detection["retried_without_vad"] is True
    assert detection["classification"] == "vocals_or_speech_over_music"
    assert detection["annotations"] == {"music": 1}


def test_normal_speech_is_decoded_once(tmp_path):
    speech = [_seg(t, t + 4.0, "We talk about systems and habits.") for t in range(0, 100, 5)]
    result, model = _run(tmp_path, with_vad=speech, without_vad=[])

    assert model.transcribe.call_count == 1
    assert result.speech_detection["classification"] == "speech"
    assert result.speech_detection["retried_without_vad"] is False


def test_instrumental_is_not_called_a_transcription_failure(tmp_path):
    result, model = _run(tmp_path, with_vad=[], without_vad=[_seg(0.0, 30.0, "[Music]"), _seg(30.0, 60.0, "♪")])

    assert result.segments == []
    assert result.speech_detection["classification"] == "instrumental_music"


def test_no_vad_hallucinations_are_dropped(tmp_path):
    ghost = _seg(40.0, 42.0, "Thank you for watching.", no_speech=0.9, logprob=-1.5)
    result, _ = _run(tmp_path, with_vad=[], without_vad=[ghost])

    assert result.segments == []
    assert result.speech_detection["classification"] == "no_speech"
    assert result.speech_detection["annotations"] == {"low_confidence_dropped": 1}


@pytest.mark.parametrize("text,kind", [
    ("Music", "music"), ("[Music]", "music"), ("(Applause)", "applause"),
    ("♪ ♪", "music"), ("♪ Last Christmas ♪", None), ("Music is my life", None),
])
def test_annotation_kind(text, kind):
    assert annotation_kind(text) == kind


def test_sparse_speech_is_not_mislabelled_as_music():
    assert _classify_audio(0.02, 0.02, True, {}, 0.10) == "sparse_speech"


def test_zero_length_sung_words_get_a_span_so_captions_keep_them():
    from services.transcription_engine.transcription.segment_processor import process_segment

    words = [SimpleNamespace(word=w, start=s, end=e, probability=0.8)
             for w, s, e in [("Last", 18.5, 18.5), ("Christmas", 18.5, 19.2), ("I", 19.2, 19.2), ("gave", 19.6, 20.0)]]
    raw = SimpleNamespace(start=18.5, end=20.0, text="Last Christmas I gave", words=words,
                          avg_logprob=-0.3, no_speech_prob=0.1)
    segment = process_segment(raw, "vid", 0, 300.0)

    assert [w.word for w in segment.words] == ["Last", "Christmas", "I", "gave"]
    assert all(w.end > w.start for w in segment.words)
    assert segment.words[2].end <= segment.words[3].start  # never runs into the next word
