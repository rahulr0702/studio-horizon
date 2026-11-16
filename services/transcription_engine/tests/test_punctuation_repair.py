"""Regression tests: a transcript that lost its sentence ends is re-decoded.

Real podcast, cycle 5: Whisper base wrote 5 sentence ends in 2,419 words (none
after minute 1), so clips were cut mid-sentence. A punctuated initial prompt
restored 269 with the same words; it is used only when punctuation collapsed.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from services.transcription_engine.entrypoint import transcribe
from services.transcription_engine.tests.test_vad_retry import _seg


def _run(tmp_path, plain, prompted):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"\x00" * 50000)
    media = MagicMock(video_id="vid", status="ready", duration_seconds=600.0, title="t", source_url=None,
                      error_message=None, local_audio_path=str(audio), local_video_path=None)
    info = SimpleNamespace(language="en", language_probability=0.9)
    model = MagicMock()
    model.transcribe.side_effect = lambda *a, **k: (iter(prompted if k.get("initial_prompt") else plain), info)
    handle = MagicMock(model=model, model_name="base", device="cpu", compute_type="int8")
    with patch("services.transcription_engine.transcription.transcriber.get_model", return_value=handle):
        status = transcribe(media, save_json_file=False, save_srt_file=False, save_vtt_file=False)
    assert status.success, status.error
    return status.result, model


def _speech(text):
    return [_seg(t, t + 5.0, text) for t in range(0, 500, 5)]       # 100 segments


def test_a_transcript_without_sentence_ends_is_repaired(tmp_path):
    result, model = _run(tmp_path, plain=_speech("and then we went to the shop and he said that it was fine"),
                         prompted=_speech("And then we went to the shop and he said that. It was fine."))
    repair = result.speech_detection["punctuation_repair"]
    assert model.transcribe.call_count == 2 and repair["applied"] is True
    assert (repair["sentence_ends"], repair["retry_sentence_ends"]) == (0, 200)
    assert result.segments[0].text.endswith("fine.")


def test_normally_punctuated_speech_is_decoded_once(tmp_path):
    result, model = _run(tmp_path, plain=_speech("We talk about systems. And habits, too."), prompted=[])
    assert model.transcribe.call_count == 1
    assert result.speech_detection["punctuation_repair"]["applied"] is False


def test_a_repair_that_changes_the_words_is_rejected(tmp_path):
    result, model = _run(tmp_path, plain=_speech("and then we went to the shop and he said that it was fine"),
                         prompted=_speech("Okay. Yes."))                # lost most of the words
    repair = result.speech_detection["punctuation_repair"]
    assert model.transcribe.call_count == 2 and repair["retried"] is True and repair["applied"] is False
    assert "shop" in result.segments[0].text
