"""Clip evaluation framework: measured dimensions, human-only dimensions, verdicts."""

from types import SimpleNamespace as W

from services.benchmark.clip_evaluation import evaluate_clip, match_reference, word_error_rate

TEXT = "Most people wait for motivation. That is the mistake. Action comes first and the feeling follows."
WORDS = [W(word=w, start=i * 0.5, end=i * 0.5 + 0.4) for i, w in enumerate(TEXT.split())]
GOOD_QUALITY = {"passed": True, "layout": "fill", "checks": [
    {"name": "aspect ratio", "ok": True, "severity": "error", "detail": ""},
    {"name": "audio-video sync", "ok": True, "severity": "error", "detail": "A/V within 0.02s"},
    {"name": "caption safe zone", "ok": True, "severity": "warning", "detail": ""},
]}
MEASURED = ("beginning_quality", "ending_quality", "speech_completeness", "caption_accuracy",
            "caption_sync", "audio_quality", "scene_continuity")


def test_a_whole_sentence_clip_passes_measured_checks_but_needs_a_human_for_usefulness():
    result = evaluate_clip(0.0, 8.0, WORDS, quality=GOOD_QUALITY, scene_cuts=[3.2],
                           loudness={"integrated_lufs": -15.0, "true_peak_dbtp": -2.0}, reference_words=WORDS)
    d = result["dimensions"]
    assert {k: d[k]["status"] for k in MEASURED} == dict.fromkeys(MEASURED, "pass")
    # no fake precision: these stay unrated until a reviewer rates them
    assert [d[k]["status"] for k in ("hook_strength", "narrative_coherence", "overall_usefulness")] == ["unrated"] * 3
    assert "Most people wait" in d["hook_strength"]["evidence"]
    assert result["verdict"] == "needs_review" and "overall_usefulness" in result["why"]

    rated = evaluate_clip(0.0, 8.0, WORDS, quality=GOOD_QUALITY, scene_cuts=[3.2], reference_words=WORDS,
                          loudness={"integrated_lufs": -15.0, "true_peak_dbtp": -2.0},
                          human={"hook_strength": 4, "narrative_coherence": 5, "overall_usefulness": 4})
    assert rated["why"] == "needs review: duration_suitability"  # 8 s is short for a speech clip


def test_cut_words_dangling_openers_and_flash_frames_are_explained():
    result = evaluate_clip(2.7, 6.2, WORDS, scene_cuts=[6.0])  # starts inside "That" (2.5-2.9)
    d = result["dimensions"]
    assert d["beginning_quality"]["status"] == "fail" and "'That'" in d["beginning_quality"]["evidence"]
    assert d["scene_continuity"]["status"] == "warn"
    assert result["verdict"] == "fail"
    opener = evaluate_clip(2.5, 8.0, WORDS)["dimensions"]["context_completeness"]
    assert opener["status"] == "warn" and "'That'" in opener["evidence"]


def test_a_source_that_starts_mid_sentence_is_flagged():
    # Real 100 s fixture: a cut of a longer recording that opens on "interview might contain".
    cut = [W(word=w, start=i * 0.5, end=i * 0.5 + 0.4) for i, w in enumerate("interview might contain seven ideas.".split())]
    d = evaluate_clip(0.0, 3.0, cut)["dimensions"]["speech_completeness"]
    assert d["status"] == "warn" and "starts mid-sentence" in d["evidence"]


def test_unknowns_are_unmeasured_not_guessed():
    d = evaluate_clip(0.0, 8.0, WORDS)["dimensions"]
    assert {d[k]["status"] for k in ("caption_accuracy", "caption_sync", "visual_framing", "audio_quality",
                                     "scene_continuity")} == {"unmeasured"}


def test_reference_moments_and_word_error_rate():
    assert word_error_rate("the very next day".split(), "the very last day".split()) == 0.25
    m = match_reference([(10, 30), (50, 70), (90, 100)], [(12, 28), (60, 80), (120, 140)])
    assert (m["reference_found"], m["selected_on_target"]) == (2, 2) and m["recall"] == 0.667


def _w(text, t0=0.0, step=0.4):
    return [W(word=w, start=t0 + i * step, end=t0 + i * step + 0.3) for i, w in enumerate(text.split())]


def test_real_benchmark_failures_are_caught():
    # Each case is a clip the cycle-4 benchmark selected and a reader rejected.
    talk = _w("Trust is built by showing the real status. Here is a practical example. "
              "Imagine a founder explaining a pricing change. She says the old model punished loyal customers.")
    setup_end = next(w.end for w in talk if w.word == "example.")
    d = evaluate_clip(0.0, setup_end + 0.1, talk)["dimensions"]
    assert d["ending_quality"]["status"] == "warn" and "set-up" in d["ending_quality"]["evidence"]
    she = next(w.start for w in talk if w.word == "She")
    d = evaluate_clip(she - 0.05, talk[-1].end + 0.1, talk)["dimensions"]
    assert d["context_completeness"]["status"] == "warn" and "'She'" in d["context_completeness"]["evidence"]

    fade = _w("last christmas I gave you my heart", t0=255.5) + _w("this year", t0=277.0)
    d = evaluate_clip(255.5, 278.4, fade, category="music")["dimensions"]["speech_completeness"]
    assert d["status"] == "warn" and "mostly instrumental" in d["evidence"]


def test_a_chorus_sung_again_later_is_reported_as_a_repeat():
    from services.benchmark.clip_evaluation import redundancy
    chorus = "never going to give you up never going to let you down"
    assert redundancy([chorus.split(), "we have known each other for so long".split(), (chorus + " again").split()]) \
        == [None, None, 0]
