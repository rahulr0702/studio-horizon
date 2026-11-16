"""Fit-with-blurred-background when a vertical crop would lose the content.

Found on a real slide recording: the centre 9:16 crop kept "...ding" of the
slide title and none of its body text.
"""

import numpy as np

from services.video_rendering_engine.crop.layout import FILL, FIT_BLUR, choose_layout, outside_detail_share
from services.video_rendering_engine.ffmpeg.command_builder import RenderCommandBuilder
from services.video_rendering_engine.profiles.registry import default_profile_registry


def _frame(detail_columns):
    img = np.zeros((180, 320), np.float32)
    for c in detail_columns:
        img[::2, c] = 255.0  # high-contrast texture in these columns
    return img


def test_text_spread_across_the_frame_reads_as_outside_detail():
    slide = _frame(range(10, 310, 3))       # detail everywhere, like text
    face = _frame(range(140, 180))          # detail only in the middle
    assert outside_detail_share(slide, 1080, 1920) > 0.6
    assert outside_detail_share(face, 1080, 1920) < 0.1


def test_choose_layout_falls_back_to_fill_when_it_cannot_measure(tmp_path):
    layout, evidence = choose_layout(str(tmp_path / "missing.mp4"), 0.0, 10.0, 1080, 1920)
    assert layout == FILL and "error" in evidence


def test_fit_blur_graph_keeps_the_whole_frame_and_still_burns_subtitles():
    profile = default_profile_registry.get("tiktok")
    cmd = RenderCommandBuilder.for_clip(
        "in.mp4", "out.mp4", 1.0, 5.0, profile, subtitle_path="subs.ass", layout=FIT_BLUR,
    ).build()
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "boxblur" in graph and "force_original_aspect_ratio=decrease" in graph
    assert "[bg][fg]overlay" in graph and "subtitles" in graph
    assert "[v0]" in cmd


def test_explicit_crop_always_fills():
    profile = default_profile_registry.get("tiktok")
    cmd = RenderCommandBuilder.for_clip(
        "in.mp4", "out.mp4", 1.0, 5.0, profile, layout=FIT_BLUR,
        crop_params={"x": 0, "y": 0, "width": 600, "height": 1066},
    ).build()
    assert "boxblur" not in cmd[cmd.index("-filter_complex") + 1]


def test_the_automatic_choice_is_recorded_on_the_clip(monkeypatch):
    # Found in the browser: the editor previewed a centre crop while the export
    # used fit_blur, because the decision was never stored anywhere.
    from services.video_rendering_engine.contracts.editable_clip import EditableClip
    from services.video_rendering_engine.rendering import orchestrator as orch

    monkeypatch.setattr(orch, "choose_layout", lambda *a, **k: (FIT_BLUR, {"outside_detail_share": 0.8}))
    clip = EditableClip(clip_id="c1", video_id="v1", start_time=1.0, end_time=6.0)
    orch.RenderOrchestrator()._build_command("in.mp4", "out.mp4", clip, default_profile_registry.get("tiktok"))
    assert clip.render_settings.layout == FIT_BLUR


def test_a_clip_that_cuts_to_a_slide_is_fitted_even_if_most_frames_are_the_speaker(monkeypatch):
    # Real lecture (cycle 5): talking head, then a whiteboard; the median frame was
    # the face, so the crop kept "...guistics?" of the title and a blank board.
    from services.video_rendering_engine.crop import layout as lay

    face = _frame(range(140, 180))
    slide = _frame(list(range(10, 100, 3)) + list(range(220, 310, 3)))  # text left and right of the centre strip
    monkeypatch.setattr(lay, "_sample_gray", lambda *a, **k: [face] * 6 + [slide] * 4)
    chosen, evidence = lay.choose_layout("x.mp4", 0, 10, 1080, 1920)
    assert chosen == FIT_BLUR and evidence["frames_losing_content"] == 0.4
    monkeypatch.setattr(lay, "_sample_gray", lambda *a, **k: [face] * 9 + [slide] * 1)  # one passing slide
    assert lay.choose_layout("x.mp4", 0, 10, 1080, 1920)[0] == FILL
