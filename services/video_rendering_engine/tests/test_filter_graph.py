"""
Tests for FFmpeg filter graph composition.
"""

from __future__ import annotations

from services.video_rendering_engine.ffmpeg.filter_graph import (
    FilterGraph,
    ScaleFilter,
    CropFilter,
    SubtitlesFilter,
    DrawtextFilter,
    ConcatFilter,
    OverlayFilter,
    ColorFilter,
    NullFilter,
)


class TestScaleFilter:
    def test_default_scale(self):
        f = ScaleFilter(1080, 1920)
        result = f.to_ffmpeg_string()
        assert "scale=1080:1920" in result
        assert "force_original_aspect_ratio=decrease" in result

    def test_with_labels(self):
        f = ScaleFilter(720, 1280).set_input("in").set_output("scaled")
        ref = f.filter_ref
        assert ref.startswith("[in]")
        assert ref.endswith("[scaled]")

    def test_with_flags(self):
        f = ScaleFilter(640, 480, flags="lanczos")
        s = f.to_ffmpeg_string()
        assert "flags=lanczos" in s


class TestCropFilter:
    def test_basic_crop(self):
        f = CropFilter(720, 1280, 100, 50)
        assert f.to_ffmpeg_string() == "crop=720:1280:100:50"

    def test_center_crop(self):
        f = CropFilter(1080, 1920, x="(1080-iw)/2", y="(1920-ih)/2")
        s = f.to_ffmpeg_string()
        assert "(1080-iw)/2" in s


class TestSubtitlesFilter:
    def test_basic_subtitles(self):
        f = SubtitlesFilter("subs.ass")
        s = f.to_ffmpeg_string()
        assert "subtitles=subs.ass" in s

    def test_with_original_size(self):
        f = SubtitlesFilter("subs.ass", original_size="1080x1920")
        s = f.to_ffmpeg_string()
        assert "original_size=1080x1920" in s


class TestDrawtextFilter:
    def test_basic_drawtext(self):
        f = DrawtextFilter("Hello", font_size=48)
        s = f.to_ffmpeg_string()
        assert "drawtext=text='Hello'" in s
        assert "font_size=48" in s

    def test_with_position(self):
        f = DrawtextFilter("Text", x="100", y="200")
        s = f.to_ffmpeg_string()
        assert "x=100" in s
        assert "y=200" in s


class TestConcatFilter:
    def test_basic_concat(self):
        f = ConcatFilter(segment_count=3)
        assert f.to_ffmpeg_string() == "concat=n=3:v=1:a=1"


class TestOverlayFilter:
    def test_default_overlay(self):
        f = OverlayFilter()
        s = f.to_ffmpeg_string()
        assert "overlay=0:0" in s


class TestColorFilter:
    def test_basic_color(self):
        f = ColorFilter(color="red", size="1920x1080")
        s = f.to_ffmpeg_string()
        assert "color=c=red" in s


class TestNullFilter:
    def test_null(self):
        f = NullFilter()
        assert f.to_ffmpeg_string() == "null"


class TestFilterGraph:
    def test_empty_graph(self):
        g = FilterGraph()
        assert g.build() == ""
        assert len(g) == 0

    def test_single_node(self):
        g = FilterGraph()
        g.add_node(ScaleFilter(1080, 1920).set_output("out"))
        result = g.build()
        assert "scale=1080:1920" in result
        assert "[out]" in result

    def test_multi_node_chain(self):
        g = FilterGraph()
        g.add_node(ScaleFilter(1080, 1920).set_output("scaled"))
        g.add_node(CropFilter(
            720, 1280, 180, 320,
        ).set_input("scaled").set_output("cropped"))
        result = g.build()
        assert "scale=" in result
        assert "crop=" in result
        assert "[scaled]" in result
        assert "[cropped]" in result

    def test_vertical_clip_pipeline(self):
        g = FilterGraph.vertical_clip_pipeline(
            target_width=1080, target_height=1920,
        )
        assert len(g) == 2
        result = g.build()
        assert "scale=" in result
        assert "crop=" in result

    def test_vertical_clip_pipeline_with_subtitles(self):
        g = FilterGraph.vertical_clip_pipeline(
            target_width=1080, target_height=1920,
            subtitle_path="subs.ass",
        )
        assert len(g) == 3
        result = g.build()
        assert "subtitles=subs.ass" in result

    def test_to_dict(self):
        g = FilterGraph()
        g.add_node(ScaleFilter(640, 480).set_output("out"))
        d = g.to_dict()
        assert len(d) == 1
        assert d[0]["filter"] == "scale"
