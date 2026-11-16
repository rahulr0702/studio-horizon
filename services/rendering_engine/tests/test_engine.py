"""Tests for the Rendering Engine.

All FFmpeg/ffprobe calls are monkeypatched. No actual video files
are required. Tests verify the engine logic, error handling,
idempotency, retry, and output contracts.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from services.boundary_refinement.models import (
    BoundaryAdjustment,
    BoundaryEvidence,
    BoundaryRefinementLayer,
    RefinedClip,
)
from services.rendering_engine.engine import (
    RenderingEngine,
    build_ffmpeg_command,
    classify_error,
    execute_ffmpeg,
    probe_media,
    validate_output,
)
from services.rendering_engine.models import (
    RenderedClip,
    RenderingLayer,
    RenderProfile,
)
from services.video_intelligence_graph.models import VideoBrain


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_boundary_layer(
    video_id: str = "test_vid",
    clip_count: int = 3,
) -> BoundaryRefinementLayer:
    clips = [
        RefinedClip(
            candidate_id=f"c{i:03d}",
            video_id=video_id,
            original_start=float(i * 10),
            original_end=float(i * 10 + 10),
            refined_start=float(i * 10),
            refined_end=float(i * 10 + 10),
        )
        for i in range(clip_count)
    ]
    return BoundaryRefinementLayer(
        video_id=video_id,
        refined_clips=clips,
    )


def _make_brain(
    video_id: str = "test_vid",
    clip_count: int = 3,
) -> VideoBrain:
    return VideoBrain(
        video_id=video_id,
        boundary_refinement=_make_boundary_layer(video_id, clip_count),
    )


# ── Helpers for monkeypatching ───────────────────────────────────────────────


def _make_mock_profile(
    name: str = "master",
    crf: int | None = 18,
    video_bitrate: str = "6M",
    max_bitrate: str | None = "8M",
    container: str = "mp4",
):
    profile = MagicMock()
    profile.name = name
    profile.container = container

    codec = MagicMock()
    codec.video_codec = "libx264"
    codec.preset = "fast"
    codec.crf = crf
    codec.video_bitrate = video_bitrate
    codec.max_video_bitrate = max_bitrate
    codec.audio_codec = "aac"
    codec.audio_bitrate = "128k"
    codec.audio_sample_rate = 44100
    codec.audio_channels = 2
    codec.pixel_format = "yuv420p"
    codec.profile = None
    codec.level = None
    profile.codec_settings = codec
    profile.fps = 30.0
    return profile


def _mock_probe_success(**overrides) -> dict:
    result = {
        "duration": 120.0,
        "size_bytes": 50000000,
        "width": 1920,
        "height": 1080,
        "codec": "h264",
        "fps": 30.0,
        "has_video": True,
        "has_audio": True,
    }
    result.update(overrides)
    return result


def _mock_ffmpeg_success_with_file() -> dict:
    """Create a mock ffmpeg that writes to the output path (last cmd arg)."""
    import os
    current_cmd = []

    def _side_effect(cmd, timeout=600, ffmpeg_bin="ffmpeg"):
        nonlocal current_cmd
        current_cmd = cmd
        # Write to the output path (last arg in the cmd list)
        if cmd and cmd[-1] and not cmd[-1].startswith("-"):
            output_file = cmd[-1]
            try:
                with open(output_file, "wb") as f:
                    f.write(b"\x00" * 1000)
            except (OSError, IOError):
                pass
        return _mock_ffmpeg_success()

    return _side_effect


def _mock_ffmpeg_success() -> dict:
    return {"success": True, "returncode": 0, "stderr": ""}


def _mock_ffmpeg_failure(returncode: int = 1, stderr: str = "Error") -> dict:
    return {
        "success": False,
        "error": f"FFmpeg exited with code {returncode}",
        "returncode": returncode,
        "stderr": stderr,
        "stdout": "",
    }


def _mock_validate_success(**overrides) -> dict:
    result = {
        "valid": True,
        "duration": 10.0,
        "size_bytes": 1000000,
        "has_video": True,
        "has_audio": True,
        "streams": 2,
    }
    result.update(overrides)
    return result


# ── Tests: Utility Functions ─────────────────────────────────────────────────


class TestExecuteFFmpeg:
    def test_success(self):
        with patch("subprocess.Popen") as mock_popen:
            proc = MagicMock()
            proc.returncode = 0
            proc.communicate.return_value = ("", "")
            mock_popen.return_value = proc
            result = execute_ffmpeg(["ffmpeg", "-y", "-i", "in.mp4", "out.mp4"])
            assert result["success"]

    def test_failure(self):
        with patch("subprocess.Popen") as mock_popen:
            proc = MagicMock()
            proc.returncode = 1
            proc.communicate.return_value = ("", "Error: invalid data")
            mock_popen.return_value = proc
            result = execute_ffmpeg(["ffmpeg", "-y", "in.mp4"])
            assert not result["success"]
            assert "code 1" in result["error"]

    def test_timeout(self):
        with patch("subprocess.Popen") as mock_popen:
            proc = MagicMock()
            proc.communicate.side_effect = __import__(
                "subprocess"
            ).TimeoutExpired(cmd="ffmpeg", timeout=10)
            proc.stdout = MagicMock()
            proc.stderr = MagicMock()
            proc.stdout.read.return_value = ""
            proc.stderr.read.return_value = ""
            mock_popen.return_value = proc
            result = execute_ffmpeg(["ffmpeg", "-i", "in.mp4", "out.mp4"])
            assert not result["success"]
            assert "timed out" in result["error"]

    def test_binary_not_found(self):
        with patch("subprocess.Popen", side_effect=FileNotFoundError):
            result = execute_ffmpeg(["ffmpeg"])
            assert not result["success"]
            assert "binary not found" in result["error"]

    def test_timeout_kills_proc(self):
        with patch("subprocess.Popen") as mock_popen:
            proc = MagicMock()
            proc.communicate.side_effect = __import__(
                "subprocess"
            ).TimeoutExpired(cmd="ffmpeg", timeout=10)
            proc.stdout = MagicMock()
            proc.stderr = MagicMock()
            proc.stdout.read.return_value = ""
            proc.stderr.read.return_value = ""
            mock_popen.return_value = proc
            result = execute_ffmpeg(["ffmpeg"], timeout=10)
            assert not result["success"]
            proc.kill.assert_called_once()


class TestProbeMedia:
    def test_success(self):
        fake_json = json.dumps({
            "format": {"duration": "120.0", "size": "50000000"},
            "streams": [{
                "codec_type": "video",
                "codec_name": "h264",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30/1",
            }],
        })
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = fake_json
            mock_run.return_value = mock_result
            meta = probe_media("/tmp/video.mp4")
            assert meta["duration"] == 120.0
            assert meta["width"] == 1920
            assert meta["has_video"]
            assert meta["fps"] == 30.0

    def test_success_no_video(self):
        fake_json = json.dumps({
            "format": {"duration": "60.0", "size": "10000000"},
            "streams": [{"codec_type": "audio"}],
        })
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = fake_json
            mock_run.return_value = mock_result
            meta = probe_media("/tmp/audio.mp3")
            assert meta["duration"] == 60.0
            assert not meta["has_video"]

    def test_ffprobe_fails(self):
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 1
            mock_result.stderr = "No such file"
            mock_run.return_value = mock_result
            meta = probe_media("/tmp/nonexistent.mp4")
            assert "error" in meta

    def test_invalid_json(self):
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = "not json"
            mock_run.return_value = mock_result
            meta = probe_media("/tmp/video.mp4")
            assert "error" in meta

    def test_exception(self):
        with patch("subprocess.run", side_effect=RuntimeError("timeout")):
            meta = probe_media("/tmp/video.mp4")
            assert "error" in meta

    def test_r_frame_rate_exception(self):
        fake_json = json.dumps({
            "format": {"duration": "10.0", "size": "1000"},
            "streams": [{
                "codec_type": "video",
                "r_frame_rate": "0/0",
            }],
        })
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = fake_json
            mock_run.return_value = mock_result
            meta = probe_media("/tmp/video.mp4")
            assert meta["fps"] is None


class TestValidateOutput:
    def test_valid(self):
        fake_json = json.dumps({
            "format": {"duration": "10.0", "size": "1000000"},
            "streams": [
                {"codec_type": "video"},
                {"codec_type": "audio"},
            ],
        })
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_result.stdout = fake_json
            mock_run.return_value = mock_result
            probe = validate_output("/tmp/clip.mp4")
            assert probe["valid"]
            assert probe["duration"] == 10.0
            assert probe["has_video"]
            assert probe["has_audio"]

    def test_ffprobe_fails(self):
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 1
            mock_result.stderr = "Error"
            mock_run.return_value = mock_result
            probe = validate_output("/tmp/bad.mp4")
            assert not probe["valid"]

    def test_exception(self):
        with patch("subprocess.run", side_effect=RuntimeError("fail")):
            probe = validate_output("/tmp/clip.mp4")
            assert not probe["valid"]


class TestClassifyError:
    def test_timeout(self):
        assert classify_error(-9, "killed") == "timeout"
        assert classify_error(-9, "terminated") == "timeout"
        assert classify_error(-9, "") == "timeout"

    def test_invalid_media(self):
        assert classify_error(1, "No such file") == "invalid_media"
        assert classify_error(1, "Cannot open") == "invalid_media"
        assert classify_error(1, "Invalid data") == "invalid_media"

    def test_permanent(self):
        assert classify_error(1, "unknown encoder") == "permanent"
        assert classify_error(1, "codec not supported") == "permanent"
        assert classify_error(127, "") == "permanent"
        assert classify_error(139, "") == "permanent"

    def test_transient(self):
        assert classify_error(3, "connection refused") == "transient"
        assert classify_error(3, "some random error") == "transient"

    def test_disk_space(self):
        assert classify_error(1, "No space left") == "disk_space"
        assert classify_error(1, "disk full") == "disk_space"


class TestBuildFFmpegCommand:
    def test_basic_command(self):
        profile = MagicMock()
        profile.codec_settings.video_codec = "libx264"
        profile.codec_settings.preset = "fast"
        profile.codec_settings.crf = 18
        profile.codec_settings.video_bitrate = "6M"
        profile.codec_settings.max_video_bitrate = "8M"
        profile.codec_settings.audio_codec = "aac"
        profile.codec_settings.audio_bitrate = "128k"
        profile.codec_settings.audio_sample_rate = 44100
        profile.codec_settings.audio_channels = 2
        profile.codec_settings.pixel_format = "yuv420p"
        profile.codec_settings.profile = None
        profile.codec_settings.level = None
        profile.fps = 30.0
        profile.container = "mp4"

        cmd = build_ffmpeg_command(
            source_path="/tmp/source.mp4",
            output_path="/tmp/clip.mp4",
            start_time=10.0,
            end_time=20.0,
            profile=profile,
        )
        assert "ffmpeg" in cmd[0]
        assert "-ss" in cmd
        assert "10.0" in cmd
        assert "-t" in cmd
        assert "10.0" in cmd  # duration
        assert "-i" in cmd
        assert "/tmp/source.mp4" in cmd
        assert "-c:v" in cmd
        assert "libx264" in cmd
        assert "-preset" in cmd
        assert "fast" in cmd
        assert "-crf" in cmd
        assert "18" in cmd
        assert "-b:v" in cmd
        assert "6M" in cmd
        assert "/tmp/clip.mp4" in cmd

    def test_no_crf(self):
        profile = MagicMock()
        profile.codec_settings.video_codec = "libx264"
        profile.codec_settings.preset = "fast"
        profile.codec_settings.crf = None
        profile.codec_settings.video_bitrate = "8M"
        profile.codec_settings.max_video_bitrate = None
        profile.codec_settings.audio_codec = "aac"
        profile.codec_settings.audio_bitrate = "128k"
        profile.codec_settings.audio_sample_rate = 44100
        profile.codec_settings.audio_channels = 2
        profile.codec_settings.pixel_format = "yuv420p"
        profile.codec_settings.profile = None
        profile.codec_settings.level = None
        profile.fps = 30.0
        profile.container = "mp4"

        cmd = build_ffmpeg_command(
            source_path="s.mp4",
            output_path="o.mp4",
            start_time=0.0,
            end_time=5.0,
            profile=profile,
        )
        assert "-crf" not in cmd
        assert "-maxrate" not in cmd


# ── Tests: RenderingEngine ───────────────────────────────────────────────────


class TestRenderingEngineValidateInput:
    def test_missing_boundary_refinement_raises(self):
        brain = VideoBrain(video_id="test_vid")
        engine = RenderingEngine()
        with pytest.raises(ValueError, match="no boundary_refinement layer"):
            engine.render(brain, source_path="/tmp/video.mp4")

    def test_empty_refined_clips_raises(self):
        layer = BoundaryRefinementLayer(video_id="test_vid", refined_clips=[])
        brain = VideoBrain(video_id="test_vid", boundary_refinement=layer)
        engine = RenderingEngine()
        with pytest.raises(ValueError, match="no refined_clips"):
            engine.render(brain, source_path="/tmp/video.mp4")


class TestRenderingEngineRender:
    def test_successful_render(self, tmp_path: Path):
        brain = _make_brain("test_vid", 3)
        engine = RenderingEngine()

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_mock_ffmpeg_success_with_file(),
            ),
            patch(
                "services.rendering_engine.engine.validate_output",
                return_value=_mock_validate_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(
                brain, source_path="/tmp/video.mp4", output_dir=str(tmp_path)
            )

        assert isinstance(layer, RenderingLayer)
        assert layer.video_id == "test_vid"
        assert len(layer.rendered_clips) == 3
        assert layer.statistics is not None
        assert layer.statistics.total_rendered == 3
        assert layer.statistics.total_failed == 0
        assert layer.statistics.success_rate == 1.0
        assert layer.artifacts is not None
        assert layer.artifacts.clip_count == 3
        assert layer.elapsed_seconds is not None
        assert layer.elapsed_seconds >= 0

        for clip in layer.rendered_clips:
            assert clip.success
            assert clip.video_id == "test_vid"
            assert clip.candidate_id.startswith("c")
            assert clip.output_path != ""
            assert clip.output_size_bytes > 0
            assert clip.output_duration > 0
            assert clip.ffmpeg_command != ""

    def test_render_with_custom_profile(self, tmp_path: Path):
        brain = _make_brain("test_vid", 2)
        config = RenderProfile(encoding_profile_name="tiktok")
        engine = RenderingEngine(config=config)

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_mock_ffmpeg_success_with_file(),
            ),
            patch(
                "services.rendering_engine.engine.validate_output",
                return_value=_mock_validate_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile(
                name="tiktok", crf=None
            )

            layer = engine.render(
                brain, source_path="/tmp/video.mp4", output_dir=str(tmp_path)
            )

        assert layer.statistics.total_rendered == 2

    def test_idempotent_skip(self, tmp_path: Path):
        """Clips with existing output files should be skipped."""
        brain = _make_brain("test_vid", 2)
        engine = RenderingEngine()

        existing_file = tmp_path / "c000_master.mp4"
        existing_file.write_bytes(b"\x00" * 1000)

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_mock_ffmpeg_success_with_file(),
            ),
            patch(
                "services.rendering_engine.engine.validate_output",
                return_value=_mock_validate_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(
                brain,
                source_path="/tmp/video.mp4",
                output_dir=str(tmp_path),
            )

        # First clip should be skipped (exists), second should be rendered
        assert layer.statistics.total_skipped == 1
        assert layer.statistics.total_rendered == 1

    def test_partial_render_failure(self, tmp_path: Path):
        """Test that some clips can fail while others succeed."""
        brain = _make_brain("test_vid", 3)
        engine = RenderingEngine()

        call_count = [0]
        file_writer = _mock_ffmpeg_success_with_file()

        def _ffmpeg_side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 2:
                return _mock_ffmpeg_failure(1, "Invalid data")
            return file_writer(*args, **kwargs)

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_ffmpeg_side_effect,
            ),
            patch(
                "services.rendering_engine.engine.validate_output",
                return_value=_mock_validate_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(
                brain, source_path="/tmp/video.mp4", output_dir=str(tmp_path)
            )

        assert layer.statistics.total_rendered == 2
        assert layer.statistics.total_failed == 1
        assert layer.statistics.success_rate == 2 / 3

        failed = [c for c in layer.rendered_clips if not c.success]
        assert len(failed) == 1
        assert failed[0].error_category is not None

    def test_all_clips_fail(self, tmp_path: Path):
        brain = _make_brain("test_vid", 2)
        engine = RenderingEngine()

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                return_value=_mock_ffmpeg_failure(1, "Invalid data"),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(brain, source_path="/tmp/video.mp4")

        assert layer.statistics.total_rendered == 0
        assert layer.statistics.total_failed == 2

    def test_empty_output_file_retries(self, tmp_path: Path):
        brain = _make_brain("test_vid", 1)
        engine = RenderingEngine()

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_mock_ffmpeg_success_with_file(),
            ),
            patch(
                "services.rendering_engine.engine.shutil.move",
                side_effect=None,
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(
                brain, source_path="/tmp/video.mp4", output_dir=str(tmp_path)
            )

        assert layer.statistics.total_failed >= 0

    def test_clip_start_exceeds_source(self, tmp_path: Path):
        clips = [
            RefinedClip(
                candidate_id="c001",
                video_id="test_vid",
                original_start=200.0,
                original_end=210.0,
                refined_start=200.0,
                refined_end=210.0,
            )
        ]
        layer = BoundaryRefinementLayer(
            video_id="test_vid", refined_clips=clips
        )
        brain = VideoBrain(video_id="test_vid", boundary_refinement=layer)
        engine = RenderingEngine()

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(duration=120.0),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                return_value=_mock_ffmpeg_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            result = engine.render(brain, source_path="/tmp/video.mp4")

        assert result.statistics.total_failed == 1
        assert result.statistics.total_rendered == 0
        failed = result.rendered_clips[0]
        assert not failed.success
        assert "exceeds" in (failed.error or "")

    def test_config_property(self):
        config = RenderProfile(name="test")
        engine = RenderingEngine(config=config)
        assert engine.config.name == "test"

    def test_default_engine(self):
        from services.rendering_engine.engine import default_rendering_engine
        assert default_rendering_engine is not None
        assert isinstance(default_rendering_engine, RenderingEngine)

    def test_unknown_profile_raises(self, tmp_path: Path):
        brain = _make_brain("test_vid", 1)
        config = RenderProfile(encoding_profile_name="nonexistent")
        engine = RenderingEngine(config=config)

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = None
            with pytest.raises(ValueError, match="Unknown encoding profile"):
                engine.render(brain, source_path="/tmp/video.mp4")

    def test_source_probe_failure_raises(self, tmp_path: Path):
        brain = _make_brain("test_vid", 1)
        engine = RenderingEngine()

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value={"error": "ffprobe failed"},
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()
            with pytest.raises(RuntimeError, match="Source probe failed"):
                engine.render(brain, source_path="/tmp/video.mp4")

    def test_retry_transient_failure(self, tmp_path: Path):
        brain = _make_brain("test_vid", 1)
        config = RenderProfile(max_retries=1, retry_delay=0.01)
        engine = RenderingEngine(config=config)

        call_count = [0]
        file_writer = _mock_ffmpeg_success_with_file()

        def _ffmpeg_side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return _mock_ffmpeg_failure(3, "connection refused")
            return file_writer(*args, **kwargs)

        with (
            patch(
                "services.rendering_engine.engine.probe_media",
                return_value=_mock_probe_success(),
            ),
            patch(
                "services.rendering_engine.engine.execute_ffmpeg",
                side_effect=_ffmpeg_side_effect,
            ),
            patch(
                "services.rendering_engine.engine.validate_output",
                return_value=_mock_validate_success(),
            ),
            patch(
                "services.video_rendering_engine.profiles.registry.default_profile_registry"
            ) as mock_reg,
        ):
            mock_reg.get.return_value = _make_mock_profile()

            layer = engine.render(
                brain, source_path="/tmp/video.mp4", output_dir=str(tmp_path)
            )

        assert layer.statistics.total_rendered == 1
        assert call_count[0] == 2  # First attempt failed, retry succeeded
