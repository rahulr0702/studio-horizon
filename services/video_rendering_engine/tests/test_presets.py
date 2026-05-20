"""
Tests for render presets.
"""

from __future__ import annotations

from services.video_rendering_engine.ffmpeg.presets import (
    RenderPreset,
    VerticalClipPreset,
    HorizontalClipPreset,
    get_preset,
    register_preset,
    render_presets,
)
from services.video_rendering_engine.contracts.export_profile import (
    TIKTOK_PROFILE,
    MASTER_PROFILE,
)
from services.video_rendering_engine.ffmpeg.command_builder import (
    SubtitleBurnMode,
)


class TestRenderPreset:
    def test_vertical_clip_preset(self):
        assert VerticalClipPreset.name == "vertical_clip"
        assert VerticalClipPreset.default_export_profile.name == "tiktok"
        assert VerticalClipPreset.subtitle_burn_mode == SubtitleBurnMode.FILTER

    def test_horizontal_clip_preset(self):
        assert HorizontalClipPreset.name == "horizontal_clip"
        assert HorizontalClipPreset.default_export_profile.name == "master"

    def test_custom_preset(self):
        preset = RenderPreset(
            name="custom_test",
            description="Custom preset for testing",
            default_export_profile=MASTER_PROFILE,
            subtitle_burn_mode=SubtitleBurnMode.COPY,
        )
        assert preset.name == "custom_test"
        assert preset.description == "Custom preset for testing"

    def test_to_dict(self):
        d = VerticalClipPreset.to_dict()
        assert d["name"] == "vertical_clip"
        assert d["subtitle_burn_mode"] == "filter"
        assert d["default_export_profile"] == "tiktok"


class TestRegistry:
    def test_get_vertical(self):
        p = get_preset("vertical_clip")
        assert p is VerticalClipPreset

    def test_get_horizontal(self):
        p = get_preset("horizontal_clip")
        assert p is HorizontalClipPreset

    def test_get_unknown(self):
        assert get_preset("nonexistent") is None

    def test_register(self):
        preset = RenderPreset(name="test_reg")
        register_preset("test_reg", preset)
        assert get_preset("test_reg") is preset
        # Cleanup
        render_presets.pop("test_reg", None)
