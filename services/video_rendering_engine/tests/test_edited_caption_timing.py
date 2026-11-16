"""Editing caption text keeps real word timing (Stage 0, fix 6).

Before: any edit, even a one-letter typo fix, discarded word timestamps and
spread the text evenly over the clip. Now edited words are aligned to the
spoken words.
"""

from __future__ import annotations

import shutil
import subprocess
from types import SimpleNamespace

import pytest

from services.video_rendering_engine.subtitle.word_timing import build_word_timed_caption_events

# "The best way to learn electronics is by building projects." with a
# realistic pause before "is" and a transcription error ("electronic").
SPOKEN = [
    ("The", 10.00, 10.18), ("best", 10.18, 10.46), ("way", 10.46, 10.70), ("to", 10.70, 10.82),
    ("learn", 10.82, 11.10), ("electronic", 11.10, 11.72), ("is", 12.40, 12.52), ("by", 12.52, 12.66),
    ("building", 12.66, 13.02), ("projects.", 13.02, 13.60),
]
CLIP = (10.0, 14.0)


def transcript(words=SPOKEN):
    return SimpleNamespace(segments=[SimpleNamespace(words=[
        SimpleNamespace(word=w, start=s, end=e) for w, s, e in words])])


def word_times(result):
    """(word, start, end) per word, recovered from the grouped events."""
    return [(e.text, e.start, e.end) for e in result.events]


def build(edited=None):
    return build_word_timed_caption_events(transcript(), *CLIP, edited_text=edited, max_words=1)


def test_typo_correction_keeps_the_exact_spoken_timestamps():
    original = build()
    fixed = build("The best way to learn electronics is by building projects.")
    assert fixed.timing_source == "word_timestamps"
    assert [(s, e) for _, s, e in word_times(fixed)] == [(s, e) for _, s, e in word_times(original)]
    assert word_times(fixed)[5] == ("electronics", 1.1, 1.72)
    assert (fixed.exact_words, fixed.interpolated_words) == (10, 0)


def test_case_and_punctuation_edits_are_exact_matches():
    fixed = build("the BEST way, to learn electronic: is by building projects!")
    assert fixed.exact_words == 10 and fixed.interpolated_words == 0
    assert word_times(fixed)[1] == ("BEST", 0.18, 0.46)


def test_deleting_words_keeps_the_others_exact():
    trimmed = build("The best way to learn electronic is building projects.")
    times = dict((w, (s, e)) for w, s, e in word_times(trimmed))
    assert times["building"] == (2.66, 3.02) and "by" not in times
    assert trimmed.dropped_words == 1


def test_splitting_a_word_stays_inside_its_spoken_span():
    split = build("The best way to learn electro nics is by building projects.")
    times = word_times(split)
    electro, nics = times[5], times[6]
    assert electro[1] == 1.1 and nics[2] == 1.72 and electro[2] == nics[1]
    assert split.interpolated_words == 2
    assert any("timed inside the real span" in w for w in split.warnings)


def test_inserted_word_uses_the_real_pause_between_neighbours():
    inserted = build("The best way to learn electronic really is by building projects.")
    times = dict((w, (s, e)) for w, s, e in word_times(inserted))
    start, end = times["really"]
    assert 1.72 <= start < end <= 2.40  # inside the pause between the spoken words
    assert times["is"] == (2.4, 2.52)


def test_inserted_word_without_a_pause_shares_its_neighbours_span():
    inserted = build("The very best way to learn electronic is by building projects.")
    times = word_times(inserted)
    assert times[0][1] == 0.0 and times[1][0] == "very" and times[1][2] <= 0.18
    starts = [s for _, s, _ in times]
    assert starts == sorted(starts)


def test_a_full_rewrite_does_not_claim_word_timing():
    rewrite = build("Subscribe for more tips every week")
    assert rewrite.events == [] and rewrite.timing_source == "none"
    assert any("not word-timed" in w for w in rewrite.warnings)


def test_a_same_length_rewrite_does_not_claim_word_timing():
    """Regression: one-to-one replacement of every word used to count as exact."""
    rewrite = build("Buy my new course on electronics today at half price.")
    assert len(rewrite.events) == 0 and rewrite.timing_source == "none"
    assert any("not word-timed" in w for w in rewrite.warnings)


def test_a_mostly_corrected_caption_still_keeps_timing():
    # 2 of 10 words corrected (80% unchanged) stays word-timed.
    fixed = build("The best way to learn electronics is by building robots.")
    assert fixed.timing_source == "word_timestamps" and fixed.exact_words == 10


def test_grouped_events_match_between_original_and_corrected_text():
    original = build_word_timed_caption_events(transcript(), *CLIP)
    fixed = build_word_timed_caption_events(
        transcript(), *CLIP, edited_text="The best way to learn electronics is by building projects.")
    assert [(e.start, e.end) for e in fixed.events] == [(e.start, e.end) for e in original.events]
    assert fixed.events[0].text.endswith("electronics")


def test_render_model_uses_word_timing_for_corrected_text():
    from orchestration.tasks import rendering
    from services.video_rendering_engine.profiles.registry import ProfileRegistry

    record = SimpleNamespace(
        clip_id="c1", video_id="v1", start_time=CLIP[0], end_time=CLIP[1], rank=1,
        caption_text="The best way to learn electronics is by building projects.",
        transcript_excerpt="The best way to learn electronic is by building projects.",
        caption_style="tiktok", profile="tiktok", edits_json="{}", engagement_score=0.5,
        reasons="[]", duration_seconds=4.0, output_path=None, render_status="pending",
    )
    clip = rendering._editable_clip_from_record(record, "v1", ProfileRegistry().get("tiktok"),
                                                transcript=transcript())
    overrides = clip.subtitle_overrides
    assert overrides.caption_timing_source == "word_timestamps"
    assert overrides.events and overrides.events[0].start == 0.0
    assert "electronics" in " ".join(e.text for e in overrides.events)
    assert not any("not word-timed" in w for w in overrides.caption_warnings)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg not installed")
def test_burned_captions_appear_exactly_in_their_word_timed_window(tmp_path):
    """Real libass render: the caption is on screen during its event only."""
    from services.video_rendering_engine.ffmpeg.command_builder import RenderCommandBuilder
    from services.video_rendering_engine.profiles.registry import ProfileRegistry
    from services.video_rendering_engine.subtitle.ass_composer import ASSStyle, make_ass_document

    profile = ProfileRegistry().get("tiktok")
    result = build_word_timed_caption_events(
        transcript(), *CLIP, edited_text="The best way to learn electronics is by building projects.")
    events = [{"start": e.start, "end": e.end, "text": e.text} for e in result.events]
    style = ASSStyle(name="Default", font_size=90, primary_color="&H00FFFFFF", outline=0, shadow=0)
    ass = tmp_path / "c.ass"
    make_ass_document(segments=events, style=style, resolution_x=profile.width,
                      resolution_y=profile.height, vertical_position_percent=50).save(str(ass))

    source = tmp_path / "black.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30:d=14",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True)
    out = tmp_path / "out.mp4"
    cmd = RenderCommandBuilder.for_clip(source_path=str(source), output_path=str(out), start_time=CLIP[0],
                                        end_time=CLIP[1], profile=profile, subtitle_path=str(ass)).build()
    subprocess.run(cmd, check=True, capture_output=True)

    def bright_pixels(t):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t}", "-i", str(out), "-frames:v", "1",
                              "-vf", "format=gray", "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
        return sum(1 for b in raw if b > 128)

    first, second = result.events[0], result.events[1]
    assert bright_pixels((first.start + first.end) / 2) > 500       # first phrase shown
    assert bright_pixels((first.end + second.start) / 2) < 50       # the real pause: nothing shown
    assert bright_pixels((second.start + second.end) / 2) > 500      # second phrase shown
