"""
Tests for ASS subtitle composition, styling, and positioning.
"""

from __future__ import annotations

from pathlib import Path

from services.video_rendering_engine.subtitle.ass_composer import (
    ASSComposer,
    ASSEvent,
    ASSStyle,
    ASSHeader,
    make_ass_document,
    _seconds_to_ass_timestamp,
)
from services.video_rendering_engine.subtitle.styler import (
    SubtitleTheme,
    SubtitleStyle,
    default_theme,
    tiktok_theme,
    youtube_short_theme,
    instagram_theme,
    get_theme,
    register_theme,
    theme_registry,
)
from services.video_rendering_engine.subtitle.positioner import (
    SubtitlePositioner,
    VerticalPosition,
    HorizontalAlignment,
)


class TestASSEvent:
    def test_create_event(self):
        e = ASSEvent(start_time=0.0, end_time=5.0, text="Hello")
        assert e.start_time == 0.0
        assert e.end_time == 5.0
        assert e.text == "Hello"
        assert e.style == "Default"

    def test_to_ass_string(self):
        e = ASSEvent(start_time=0.0, end_time=5.5, text="Hello world")
        s = e.to_ass_string()
        assert s.startswith("Dialogue:")
        assert "Hello world" in s
        assert "0:00:00.00" in s
        assert "0:00:05.50" in s


class TestASSStyle:
    def test_default_style(self):
        s = ASSStyle()
        assert s.font_name == "Arial"
        assert s.font_size == 48
        assert s.alignment == 2

    def test_to_ass_string(self):
        s = ASSStyle(name="Custom", font_size=56, alignment=7)
        result = s.to_ass_string()
        assert result.startswith("Style: Custom,")
        assert "56" in result
        assert "7" in result


class TestASSHeader:
    def test_default_header(self):
        h = ASSHeader()
        header_str = h.to_ass_header()
        assert "[Script Info]" in header_str
        assert "PlayResX: 1920" in header_str
        assert "PlayResY: 1080" in header_str

    def test_custom_resolution(self):
        h = ASSHeader(play_res_x=1080, play_res_y=1920)
        header_str = h.to_ass_header()
        assert "PlayResX: 1080" in header_str
        assert "PlayResY: 1920" in header_str


class TestASSComposer:
    def test_empty_composer(self):
        c = ASSComposer()
        doc = c.build()
        assert "[Script Info]" in doc
        assert "[V4+ Styles]" in doc
        assert "[Events]" in doc

    def test_with_event(self):
        c = ASSComposer()
        c.add_event(ASSEvent(start_time=0.0, end_time=5.0, text="Test"))
        doc = c.build()
        assert "Test" in doc

    def test_with_style_and_event(self):
        c = ASSComposer()
        c.set_header(ASSHeader(play_res_x=1080, play_res_y=1920))
        c.add_style(ASSStyle(name="Custom", font_size=48))
        c.add_event(ASSEvent(start_time=0.0, end_time=3.0, text="Hello"))
        doc = c.build()
        assert "Hello" in doc
        assert "Custom" in doc
        assert "PlayResX: 1080" in doc

    def test_save_creates_file(self, tmp_path: Path):
        c = ASSComposer()
        c.add_event(ASSEvent(start_time=0.0, end_time=1.0, text="Test"))
        path = tmp_path / "test.ass"
        c.save(str(path))
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "Test" in content

    def test_to_dict(self):
        c = ASSComposer()
        c.add_event(ASSEvent(start_time=0.0, end_time=1.0, text="T"))
        d = c.to_dict()
        assert d["events_count"] == 1


class TestMakeAssDocument:
    def test_single_segment(self):
        segments = [{"start": 0.0, "end": 5.0, "text": "Hello world"}]
        composer = make_ass_document(segments)
        doc = composer.build()
        assert "Hello world" in doc
        assert "PlayResX: 1080" in doc

    def test_multiple_segments(self):
        segments = [
            {"start": 0.0, "end": 2.0, "text": "First"},
            {"start": 2.5, "end": 5.0, "text": "Second"},
        ]
        composer = make_ass_document(segments)
        doc = composer.build()
        assert "First" in doc
        assert "Second" in doc

    def test_vertical_position(self):
        segments = [{"start": 0.0, "end": 1.0, "text": "Test"}]
        composer = make_ass_document(segments, vertical_position_percent=75.0)
        # margin_v should be roughly 25% of 1920 = 480
        doc = composer.build()
        assert "Test" in doc


class TestTimestampConversion:
    def test_zero(self):
        assert _seconds_to_ass_timestamp(0.0) == "0:00:00.00"

    def test_minutes(self):
        assert _seconds_to_ass_timestamp(65.0) == "0:01:05.00"

    def test_hours(self):
        assert _seconds_to_ass_timestamp(3661.5) == "1:01:01.50"


class TestSubtitleTheme:
    def test_default_theme(self):
        assert default_theme.name == "default"
        assert default_theme.default_style.font_size == 48

    def test_tiktok_theme(self):
        assert tiktok_theme.name == "tiktok"
        assert tiktok_theme.default_style.font_size == 56
        assert tiktok_theme.default_style.bold

    def test_theme_to_ass_style(self):
        style = default_theme.default_style.to_ass_style()
        assert style.font_name == "Arial"
        assert style.font_size == 48

    def test_get_theme(self):
        assert get_theme("tiktok") is tiktok_theme
        assert get_theme("nonexistent") is None

    def test_register_theme(self):
        new_theme = SubtitleTheme(
            name="custom_test",
            default_style=SubtitleStyle(
                name="Custom", font_name="Times", font_size=72,
                primary_color="&H00FF0000", outline_color="&H00000000",
                outline_width=1.0, shadow_width=0.0, background_opacity=0.0,
                alignment=2, margin_vertical=30,
            ),
        )
        register_theme("custom_test", new_theme)
        assert get_theme("custom_test") is new_theme
        # Cleanup
        theme_registry.pop("custom_test", None)

    def test_get_all_styles(self):
        styles = default_theme.get_all_styles()
        assert len(styles) == 1
        assert styles[0].name == "Default"


class TestSubtitlePositioner:
    def test_default_position(self):
        p = SubtitlePositioner()
        assert p.alignment == 2
        assert p.vertical == VerticalPosition.BOTTOM_THIRD
        assert p.horizontal == HorizontalAlignment.CENTER

    def test_top_center(self):
        p = SubtitlePositioner(
            vertical=VerticalPosition.TOP,
            horizontal=HorizontalAlignment.CENTER,
        )
        assert p.alignment == 8

    def test_margins_scaled(self):
        p = SubtitlePositioner(
            resolution_x=1080, resolution_y=1920, safe_zone_percent=5.0,
        )
        assert p.margin_v == 96
        assert p.margin_l == 54
        assert p.margin_r == 54

    def test_to_dict(self):
        p = SubtitlePositioner()
        d = p.to_dict()
        assert d["alignment"] == 2
        assert d["vertical"] == "bottom_third"


class TestSubtitleStyleRef:
    def test_from_profile(self):
        from services.video_rendering_engine.contracts.export_profile import (
            SubtitleStyleRef,
        )
        ref = SubtitleStyleRef(style_name="tiktok", font_size=56)
        assert ref.style_name == "tiktok"
        assert ref.font_size == 56
        assert ref.karaoke_enabled is False
