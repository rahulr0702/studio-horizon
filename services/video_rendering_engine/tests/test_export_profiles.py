"""
Tests for export profile contracts and pre-defined profiles.
"""

from __future__ import annotations

from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
    PlatformTarget,
    TIKTOK_PROFILE,
    YOUTUBE_SHORTS_PROFILE,
    INSTAGRAM_REELS_PROFILE,
    MASTER_PROFILE,
)


class TestExportProfile:
    def test_default_profile(self):
        p = ExportProfile(name="test")
        assert p.width == 1080
        assert p.height == 1920
        assert p.fps == 30.0
        assert p.container == "mp4"
        assert p.platform == PlatformTarget.CUSTOM

    def test_custom_profile(self):
        p = ExportProfile(
            name="custom_4k",
            platform=PlatformTarget.CUSTOM,
            width=3840,
            height=2160,
            fps=60.0,
        )
        assert p.resolution == (3840, 2160)
        assert p.label == "3840x2160 @ 60.0fps"
        assert not p.is_vertical

    def test_is_vertical(self):
        p = ExportProfile(name="v", height=1920, width=1080)
        assert p.is_vertical

    def test_to_dict(self):
        p = ExportProfile(name="test")
        d = p.to_dict()
        assert d["name"] == "test"
        assert d["width"] == 1080

    def test_to_ffmpeg_output_args(self):
        p = ExportProfile(name="test")
        args = p.to_ffmpeg_output_args()
        assert "-c:v" in args
        assert "libx264" in args
        assert "-b:v" in args
        assert "-c:a" in args
        assert "aac" in args
        assert "-pix_fmt" in args
        assert "-r" in args
        assert "30.0" in args


class TestPredefinedProfiles:
    def test_tiktok_profile(self):
        p = TIKTOK_PROFILE
        assert p.name == "tiktok"
        assert p.platform == PlatformTarget.TIKTOK
        assert p.width == 1080
        assert p.height == 1920
        assert p.fps == 30.0
        assert p.is_vertical

    def test_youtube_shorts_profile(self):
        p = YOUTUBE_SHORTS_PROFILE
        assert p.name == "youtube_shorts"
        assert p.platform == PlatformTarget.YOUTUBE_SHORTS
        assert p.is_vertical

    def test_instagram_reels_profile(self):
        p = INSTAGRAM_REELS_PROFILE
        assert p.name == "instagram_reels"
        assert p.platform == PlatformTarget.INSTAGRAM_REELS
        assert p.is_vertical

    def test_master_profile(self):
        p = MASTER_PROFILE
        assert p.name == "master"
        assert p.platform == PlatformTarget.MASTER
        assert not p.is_vertical
        assert p.codec_settings.crf == 18

    def test_tiktok_ffmpeg_args(self):
        args = TIKTOK_PROFILE.to_ffmpeg_output_args()
        assert "-b:v" in args
        idx = args.index("-b:v")
        assert args[idx + 1] == "6M"


class TestPlatformTarget:
    def test_enum_values(self):
        assert PlatformTarget.TIKTOK.value == "tiktok"
        assert PlatformTarget.YOUTUBE_SHORTS.value == "youtube_shorts"
        assert PlatformTarget.INSTAGRAM_REELS.value == "instagram_reels"
        assert PlatformTarget.CUSTOM.value == "custom"

    def test_all_platforms_have_profiles(self):
        assert TIKTOK_PROFILE.platform == PlatformTarget.TIKTOK
        assert YOUTUBE_SHORTS_PROFILE.platform == PlatformTarget.YOUTUBE_SHORTS
        assert INSTAGRAM_REELS_PROFILE.platform == PlatformTarget.INSTAGRAM_REELS
