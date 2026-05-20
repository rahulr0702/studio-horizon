"""
Tests for the RenderCommandBuilder.
"""

from __future__ import annotations

from services.video_rendering_engine.ffmpeg.command_builder import (
    RenderCommandBuilder,
    EncoderSettings,
    SubtitleBurnMode,
)
from services.video_rendering_engine.ffmpeg.filter_graph import FilterGraph
from services.video_rendering_engine.contracts.export_profile import (
    TIKTOK_PROFILE,
)


class TestEncoderSettings:
    def test_defaults(self):
        e = EncoderSettings()
        assert e.video_codec == "libx264"
        assert e.audio_codec == "aac"

    def test_from_profile(self):
        e = EncoderSettings.from_profile(TIKTOK_PROFILE)
        assert e.video_bitrate == "6M"

    def test_to_output_args(self):
        e = EncoderSettings(video_codec="libx264", crf=18)
        args = e.to_output_args()
        assert "-c:v" in args
        assert "-crf" in args
        assert "18" in args

    def test_to_dict(self):
        e = EncoderSettings()
        d = e.to_dict()
        assert d["video_codec"] == "libx264"


class TestRenderCommandBuilder:
    def test_build_minimal(self):
        cmd = RenderCommandBuilder()
        cmd.input("source.mp4")
        cmd.output("out.mp4")
        result = cmd.build()
        assert result[0] == "ffmpeg"
        assert "-y" in result
        assert "-i" in result
        assert "source.mp4" in result
        assert "out.mp4" in result

    def test_build_raises_without_input(self):
        cmd = RenderCommandBuilder()
        cmd.output("out.mp4")
        import pytest
        with pytest.raises(RuntimeError, match="Input path not set"):
            cmd.build()

    def test_build_raises_without_output(self):
        cmd = RenderCommandBuilder()
        cmd.input("source.mp4")
        import pytest
        with pytest.raises(RuntimeError, match="Output path not set"):
            cmd.build()

    def test_start_end(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        cmd.start_end(10.0, 20.0)
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-ss" in result
        assert "10.0" in result
        assert "-t" in result
        assert "10.0" in result  # 20 - 10 = 10

    def test_filter_complex(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        graph = FilterGraph()
        from services.video_rendering_engine.ffmpeg.filter_graph import ScaleFilter
        graph.add_node(ScaleFilter(1080, 1920))
        cmd.filter_complex(graph)
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-filter_complex" in result
        fc_idx = result.index("-filter_complex")
        assert "scale=1080:1920" in result[fc_idx + 1]

    def test_encoder_settings(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        cmd.encoder(EncoderSettings(video_codec="libx264", crf=18))
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-c:v" in result
        assert "libx264" in result
        assert "-crf" in result
        assert "18" in result

    def test_encoder_from_profile(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        cmd.encoder(TIKTOK_PROFILE)
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-b:v" in result
        idx = result.index("-b:v")
        assert result[idx + 1] == "6M"

    def test_no_audio(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4").no_audio().output("out.mp4")
        result = cmd.build()
        assert "-an" in result

    def test_no_video(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4").no_video().output("out.mp4")
        result = cmd.build()
        assert "-vn" in result

    def test_movflags(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4").movflags("+faststart").output("out.mp4")
        result = cmd.build()
        assert "-movflags" in result
        assert "+faststart" in result

    def test_log_level(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4").log_level("debug").output("out.mp4")
        result = cmd.build()
        assert "-loglevel" in result
        assert "debug" in result

    def test_add_metadata(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        cmd.add_metadata("title", "My Clip")
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-metadata" in result
        assert "title=My Clip" in result

    def test_add_map(self):
        cmd = RenderCommandBuilder()
        cmd.input("src.mp4")
        cmd.add_map("[v0]")
        cmd.add_map("0:a?")
        cmd.output("out.mp4")
        result = cmd.build()
        assert "-map" in result
        assert "[v0]" in result
        assert "0:a?" in result

    def test_for_clip_factory(self):
        cmd = RenderCommandBuilder.for_clip(
            source_path="source.mp4",
            output_path="clip_output.mp4",
            start_time=10.0,
            end_time=20.0,
            profile=TIKTOK_PROFILE,
        )
        result = cmd.build()
        assert "ffmpeg" in result[0]
        assert "-i" in result
        assert "source.mp4" in result
        assert "-ss" in result
        assert "10.0" in result
        assert "-t" in result
        assert "10.0" in result
        assert "-filter_complex" in result
        cmd_str = " ".join(result)
        assert "scale=1080:1920" in cmd_str
        assert "clip_output.mp4" in result

    def test_for_clip_with_subtitles(self):
        cmd = RenderCommandBuilder.for_clip(
            source_path="source.mp4",
            output_path="clip.mp4",
            start_time=0.0,
            end_time=5.0,
            profile=TIKTOK_PROFILE,
            subtitle_path="subs.ass",
        )
        result = cmd.build()
        assert "subtitles=subs.ass" in " ".join(result)

    def test_for_clip_with_crop(self):
        cmd = RenderCommandBuilder.for_clip(
            source_path="source.mp4",
            output_path="clip.mp4",
            start_time=0.0,
            end_time=5.0,
            profile=TIKTOK_PROFILE,
            crop_params={"x": 100, "y": 50, "width": 720, "height": 1280},
        )
        result = cmd.build()
        cmd_str = " ".join(result)
        assert "crop=720:1280:100:50" in cmd_str
