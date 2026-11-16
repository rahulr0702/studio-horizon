"""Caption document model and ASS export."""

import copy
import re
from types import SimpleNamespace as W

import pytest

from services.caption_engine.ass import render_ass
from services.caption_engine.model import (
    PRESETS, build_document, cue_tokens, edit_cue_text, effective_style, layout_cue,
    rebase_document, regroup, set_cue_timing, validate_document, validate_style_patch,
)

WORDS = [W(word=w, start=10 + i * 0.5, end=10 + i * 0.5 + 0.4) for i, w in enumerate(
    "Discipline is not a feeling. It is a decision you make again and again.".split())]


def _doc(grouping="phrase"):
    # 60 chars: each test sentence is one cue (grouping caps are tested separately)
    return regroup(build_document(WORDS, 10.0, 20.0, grouping), grouping, 60)


def test_document_is_clip_relative_and_grouped():
    doc = regroup(_doc("sentence"), "sentence", 60)
    assert doc["tokens"][0]["start"] == 0.0 and doc["duration"] == 10.0
    assert [len(c["token_ids"]) for c in doc["cues"]] == [5, 9]
    # a long sentence is split at the character budget instead of filling the screen
    assert len(regroup(_doc("sentence"), "sentence", 20)["cues"]) > 2
    assert len(_doc("word")["cues"]) == 14


def test_text_edit_keeps_spoken_timing_of_unchanged_words():
    doc = _doc("sentence")
    before = {t["text"]: (t["start"], t["end"]) for t in doc["tokens"]}
    edit_cue_text(doc, "c0", "Discipline is never a feeling.")
    after = cue_tokens(doc, doc["cues"][0])
    assert [t["text"] for t in after] == ["Discipline", "is", "never", "a", "feeling."]
    assert (after[0]["start"], after[0]["end"]) == before["Discipline"]
    assert (after[4]["start"], after[4]["end"]) == before["feeling."]
    never = after[2]
    assert never["src"] == "edited" and before["not"][0] <= never["start"] < never["end"] <= before["not"][1]
    validate_document(doc)


def test_cue_timing_moves_words_and_respects_neighbours():
    doc = _doc("sentence")
    set_cue_timing(doc, "c1", 2.6, 6.0)
    tokens = cue_tokens(doc, doc["cues"][1])
    assert tokens[0]["start"] == 2.6 and tokens[-1]["end"] == 6.0
    with pytest.raises(ValueError):
        set_cue_timing(doc, "c1", 1.0, 6.0)  # would overlap the first cue


def test_trim_keeps_edits_and_pulls_in_new_words():
    doc = _doc("sentence")
    edit_cue_text(doc, "c1", "It is a CHOICE you make again and again.")
    rebase_document(doc, WORDS, 12.5, 20.0)  # trimmed the first sentence away
    texts = [t["text"] for t in doc["tokens"]]
    assert texts[0] == "It" and "CHOICE" in texts and "Discipline" not in texts
    assert doc["tokens"][0]["start"] == 0.0
    rebase_document(doc, WORDS, 10.0, 20.0)  # extended back
    texts = [t["text"] for t in doc["tokens"]]
    assert texts[:2] == ["Discipline", "is"] and "CHOICE" in texts


def test_project_change_never_deletes_a_clip_override():
    project = {"preset": "creator_bold", "fill": "#FF0000"}
    clip = {"fill": "#00FF00"}
    assert effective_style(project, clip)["fill"] == "#00FF00"
    assert effective_style(project, {})["fill"] == "#FF0000"
    assert effective_style(project, {"preset": "clean"})["font"]["family"] == "Lato"


def test_validation_rejects_bad_input():
    for bad in ({"nope": 1}, {"fill": "red"}, {"box": {"x": 3}}, {"font": {"family": "Comic Sans"}}):
        with pytest.raises(ValueError):
            validate_style_patch(bad)
    doc = _doc()
    doc["tokens"][0]["end"] = 99
    with pytest.raises(ValueError):
        validate_document(doc)


def _ass(preset):
    style = effective_style({"preset": preset}, None)
    doc = _doc(style["grouping"])
    regroup(doc, style["grouping"], style["max_chars"])
    return render_ass(doc, style, 1080, 1920, "tiktok"), doc


def test_three_presets_render_differently():
    clean, _ = _ass("clean")
    karaoke, k_doc = _ass("karaoke")
    bold, _ = _ass("creator_bold")
    style_line = lambda a: next(l for l in a.splitlines() if l.startswith("Style:")).split(",")
    assert style_line(clean)[1] == "Lato" and style_line(clean)[15] == "3"       # boxed sentences
    assert style_line(karaoke)[1] == "Poppins ExtraBold" and style_line(karaoke)[15] == "1"
    assert style_line(bold)[1] == "Anton"
    assert "DISCIPLINE" in bold and r"\fscx112" in bold                          # uppercase + pop
    assert r"\fad(" in clean and r"\1c" not in clean                              # fade, no highlight
    # karaoke: one time slice per spoken word, the active word coloured
    assert karaoke.count(r"\1c&H0000D4FF") >= len(k_doc["tokens"])


def test_captions_stay_inside_the_platform_safe_zone():
    style = effective_style({"preset": "karaoke"}, {"box": {"x": 0.98, "y": 0.97}})
    lay = layout_cue(["one", "two", "three"], style, 1080 / 1920, "tiktok")
    assert lay["box"]["x"] + lay["box"]["width"] / 2 <= 0.84 + 1e-6
    assert max(lay["line_y"]) <= 0.78
    ass, _ = _ass("karaoke")
    ys = [float(m) for m in re.findall(r"\\pos\([\d.]+,([\d.]+)\)", ass)]
    assert ys and max(ys) <= 0.78 * 1920


def test_every_preset_has_complete_settings():
    keys = set(PRESETS["karaoke"])
    assert all(set(p) == keys for p in PRESETS.values())


def test_clean_sentences_never_fill_the_frame_with_more_than_two_lines():
    # Found in the browser and the export: a 61-character sentence became a
    # four-line caption covering a third of the 9:16 frame.
    text = "If a render failed, keep the error visible instead of showing a fake success state."
    words = [W(word=w, start=i * 0.3, end=i * 0.3 + 0.25) for i, w in enumerate(text.split())]
    style = effective_style({"preset": "clean"}, None)
    doc = regroup(build_document(words, 0.0, 10.0, "sentence"), "sentence", style["max_chars"])
    lines = [len(layout_cue([t["text"] for t in cue_tokens(doc, c)], style, 1080 / 1920, "tiktok")["lines"])
             for c in doc["cues"]]
    assert max(lines) <= 2, lines


def test_words_added_to_back_to_back_speech_stay_inside_their_cue():
    # Found in the browser (cycle 5): appending a word to a caption whose next
    # caption starts the instant it ends made the save fail with "Captions must
    # not overlap" - the new word was timed after the cue, inside the next one.
    tight = [W(word=w, start=i * 0.4, end=(i + 1) * 0.4) for i, w in enumerate("interview might contain six or seven".split())]
    doc = regroup(build_document(tight, 0.0, 3.0, "word"), "phrase", 20)  # first cue: "interview might"
    first, second = doc["cues"][0], doc["cues"][1]
    bounds = (first["start"], first["end"])
    text = " ".join(t["text"] for t in cue_tokens(doc, first))
    for edited in (text + " extra", "extra " + text, text.replace(" ", " extra ", 1)):
        d = edit_cue_text(copy.deepcopy(doc), first["id"], edited)
        validate_document(d)  # no overlap with the next caption
        assert (d["cues"][0]["start"], d["cues"][0]["end"]) == bounds and d["cues"][1]["start"] == second["start"]
        assert "extra" in [t["text"] for t in cue_tokens(d, d["cues"][0])]
