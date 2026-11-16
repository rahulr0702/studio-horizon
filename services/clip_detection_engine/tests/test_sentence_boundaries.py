"""Regression tests: legacy candidates follow sentences, not a timer.

Before this change the generator emitted fixed 15/20/30/45 s windows that
started and ended mid-sentence and often mid-word (reproduced on real
transcripts, see PROJECT_STATUS.md, Phase 1 baseline).
"""

from types import SimpleNamespace

import pytest

from services.boundary_refinement.speech import build_speech_boundary_index
from services.clip_detection_engine.config import ClipDetectionConfig
from services.clip_detection_engine.segmentation.clip_generator import ClipGenerator

WORD = 0.4
GAP = 0.1


def _words(sentences, start=0.0, pause=0.3):
    """Timed words; each sentence's last word carries its punctuation."""
    words, spans, t = [], [], start
    for sentence in sentences:
        tokens = sentence.split()
        first = t
        for token in tokens:
            words.append(SimpleNamespace(word=token, start=round(t, 3), end=round(t + WORD, 3), confidence=0.9))
            t += WORD + GAP
        spans.append((first, words[-1].end))
        t += pause
    return words, spans


def _transcript(words, segment_size=11):
    """Whisper-like segments that cut across sentence boundaries."""
    segments = []
    for n in range(0, len(words), segment_size):
        chunk = words[n:n + segment_size]
        text = " ".join(w.word for w in chunk)
        duration = chunk[-1].end - chunk[0].start
        segments.append(SimpleNamespace(
            index=len(segments), start=chunk[0].start, end=chunk[-1].end,
            text=text, text_normalised=text, words=chunk,
            words_per_second=len(chunk) / duration, confidence=0.9,
        ))
    return SimpleNamespace(
        segments=segments, video_id="vid", duration_seconds=words[-1].end + 1.0,
    )


@pytest.fixture
def config():
    cfg = ClipDetectionConfig()
    cfg.MIN_CLIP_DURATION = 5.0
    cfg.MAX_CLIP_DURATION = 45.0
    cfg.INCLUDABLE_SCORE_THRESHOLD = 0.0
    cfg.MERGE_SCORE_THRESHOLD = 0.0
    cfg.MAX_MERGE_GAP_SECONDS = 2.0
    cfg.MAX_SEGMENTS_PER_CLUSTER = 10
    cfg.CLIP_DURATIONS = (15.0, 20.0, 30.0)
    return cfg


SENTENCES = [
    "Here is the secret nobody tells you about building habits.",
    "You do not rise to the level of your goals.",
    "You fall to the level of your systems every single day.",
    "So the real question is what system you are running right now.",
    "Most people never ask it.",
    "But the ones who do change everything about their results.",
    "That is why I wake up at five and write before anything else.",
    "It is not discipline, it is design.",
] * 2


def test_every_candidate_contains_whole_sentences_and_no_word_cuts(config):
    words, spans = _words(SENTENCES)
    clips = ClipGenerator(config).generate(_transcript(words), "vid")

    assert clips
    for clip in clips:
        for s_start, s_end in spans:
            eps = 1e-6  # padding may run exactly up to the neighbouring word
            inside = clip.start_time <= s_start + eps and s_end <= clip.end_time + eps
            outside = s_end <= clip.start_time + eps or s_start >= clip.end_time - eps
            assert inside or outside, (clip.start_time, clip.end_time, s_start, s_end)
        for w in words:
            assert not (w.start < clip.start_time < w.end), clip.start_time
            assert not (w.start < clip.end_time < w.end), clip.end_time


def test_durations_follow_content_not_fixed_targets(config):
    words, _ = _words(SENTENCES)
    clips = ClipGenerator(config).generate(_transcript(words), "vid")
    durations = {round(c.duration, 1) for c in clips}

    assert len(durations) >= 3
    assert not durations <= {15.0, 20.0, 30.0}


def test_unpunctuated_lyrics_still_yield_clips_on_word_edges(config):
    # One 60 s "sentence" with pauses between lines, like Whisper lyrics.
    line = "last christmas i gave you my heart"
    words, t = [], 0.0
    for _ in range(14):
        for token in line.split():
            words.append(SimpleNamespace(word=token, start=round(t, 3), end=round(t + WORD, 3), confidence=0.8))
            t += WORD + GAP
        t += 0.8  # pause between lines
    words[-1].word += "."
    clips = ClipGenerator(config).generate(_transcript(words), "vid")

    assert clips
    for clip in clips:
        assert clip.duration <= config.MAX_CLIP_DURATION + 2 * config.CLIP_PADDING_SECONDS
        for w in words:
            assert not (w.start < clip.start_time < w.end)
            assert not (w.start < clip.end_time < w.end)


def _index(sentences):
    words, _ = _words(sentences)
    transcript = _transcript(words)
    return build_speech_boundary_index(SimpleNamespace(
        transcript=transcript, metadata=SimpleNamespace(duration_seconds=transcript.duration_seconds),
    )), words


def test_connective_opening_is_penalised_and_explained():
    index, words = _index(["And that is the whole point."])
    reasons = []
    score = ClipGenerator._opening_penalty(index, words[0].start, 0.5, reasons)
    assert score < 0.5
    assert any('opens with "and"' in r for r in reasons)

    index, words = _index(["That is the whole point."])
    reasons = []
    assert ClipGenerator._opening_penalty(index, words[0].start, 0.5, reasons) == 0.5
    assert reasons == []


def test_question_answered_next_is_an_incomplete_ending():
    index, words = _index(["Why would you ever go back?", "Because the old way was better."])
    question_end = index.sentences[0].end
    reasons = []
    assert ClipGenerator._ending_penalty(index, question_end, 0.5, reasons) < 0.5
    assert reasons == ["ends on a question that is answered next"]

    reasons = []
    assert ClipGenerator._ending_penalty(index, index.sentences[1].end, 0.5, reasons) == 0.5


def test_a_set_up_sentence_followed_by_its_payoff_is_an_incomplete_ending():
    # Real 100 s explainer (cycle 4 benchmark): clip #4 ended on
    # "Here is a practical example." and the example came after the clip.
    index, _ = _index(["Trust is built by showing the real status.", "Here is a practical example.",
                       "Imagine a founder explaining a pricing change."])
    reasons = []
    assert ClipGenerator._ending_penalty(index, index.sentences[1].end, 0.5, reasons) < 0.5
    assert reasons == ["ends on a set-up that is paid off next"]
    reasons = []  # a statement that happens to start with "Here" is not a set-up
    index, _ = _index(["Here the old model punished loyal customers.", "That is a complete thought."])
    assert ClipGenerator._ending_penalty(index, index.sentences[0].end, 0.5, reasons) == 0.5 and not reasons


def test_padding_never_runs_past_the_end_of_the_media(config):
    words, _ = _words(SENTENCES)
    transcript = _transcript(words)
    transcript.duration_seconds = words[-1].end + 0.1  # less room than the padding
    clips = ClipGenerator(config).generate(transcript, "vid")

    assert clips
    assert max(c.end_time for c in clips) <= transcript.duration_seconds
