"""
Tests for the RenderOrchestrator.

Most tests use monkeypatching/tmp paths since actual FFmpeg
is not available in unit tests.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
    CropOverride,
)
from services.video_rendering_engine.contracts.export_profile import (
    TIKTOK_PROFILE,
    MASTER_PROFILE,
)
from services.video_rendering_engine.rendering.orchestrator import (
    RenderOrchestrator,
    RenderResult,
    default_render_orchestrator,
)


class TestRenderResult:
    def test_success_result(self):
        r = RenderResult(
            success=True,
            clip_id="clip_001",
            output_path="/tmp/clip.mp4",
            duration_ms=5000.0,
            output_size_bytes=1000000,
        )
        assert r.success
        assert r.clip_id == "clip_001"
        assert r.duration_ms == 5000.0

    def test_failure_result(self):
        r = RenderResult(
            success=False,
            clip_id="clip_001",
            error="Something went wrong",
        )
        assert not r.success
        assert r.error == "Something went wrong"

    def test_to_dict(self):
        r = RenderResult(success=True, clip_id="c1")
        d = r.to_dict()
        assert d["success"]
        assert d["clip_id"] == "c1"


class TestRenderOrchestrator:
    def test__execute_ffmpeg_success(self):
        orch = RenderOrchestrator()
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 0
            mock_run.return_value = mock_result
            result = orch._execute_ffmpeg(["ffmpeg", "-y", "-i", "in.mp4", "out.mp4"])
            assert result["success"]

    def test__execute_ffmpeg_failure(self):
        orch = RenderOrchestrator()
        with patch("subprocess.run") as mock_run:
            mock_result = MagicMock()
            mock_result.returncode = 1
            mock_result.stderr = "Error: invalid data"
            mock_run.return_value = mock_result
            result = orch._execute_ffmpeg(["ffmpeg", "-y", "in.mp4"])
            assert not result["success"]
            assert "FFmpeg exited with code 1" in result["error"]

    def test__execute_ffmpeg_timeout(self):
        orch = RenderOrchestrator()
        with patch("subprocess.run", side_effect=__import__("subprocess").TimeoutExpired(cmd="ffmpeg", timeout=10)):
            result = orch._execute_ffmpeg(["ffmpeg"])
            assert not result["success"]
            assert "timed out" in result["error"]

    def test__execute_ffmpeg_binary_not_found(self):
        orch = RenderOrchestrator()
        with patch("subprocess.run", side_effect=FileNotFoundError):
            result = orch._execute_ffmpeg(["ffmpeg"])
            assert not result["success"]
            assert "FFmpeg binary not found" in result["error"]

    def test__determine_crop_with_overrides(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="c1", video_id="v1", start_time=0.0, end_time=5.0,
        )
        crop = CropOverride(x=50, y=100, width=720, height=1280)
        clip.apply_crop(crop)
        orch = RenderOrchestrator()
        result = orch._determine_crop(clip, TIKTOK_PROFILE)
        assert result is not None
        assert result["x"] == 50
        assert result["y"] == 100
        assert result["width"] == 720

    def test__determine_crop_without_overrides(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="c1", video_id="v1", start_time=0.0, end_time=5.0,
        )
        orch = RenderOrchestrator()
        result = orch._determine_crop(clip, TIKTOK_PROFILE)
        assert result is None

    def test__build_command(self):
        clip = EditableClip.from_clip_candidate(
            clip_id="c1", video_id="v1", start_time=10.0, end_time=20.0,
        )
        orch = RenderOrchestrator()
        cmd = orch._build_command(
            source_path="source.mp4",
            output_path="/tmp/out.mp4",
            clip=clip,
            profile=TIKTOK_PROFILE,
        )
        assert "source.mp4" in cmd
        assert "/tmp/out.mp4" in cmd
        assert "10.0" in cmd  # ss

    def test__prepare_subtitles_no_subtitle_dir(self, tmp_path: Path):
        # Ensure subtitles are skipped when subtitle_enabled=False
        clip = EditableClip.from_clip_candidate(
            clip_id="c1", video_id="v1", start_time=0.0, end_time=5.0,
        )
        clip.render_settings.subtitle_enabled = False
        orch = RenderOrchestrator()
        result = orch._prepare_subtitles(clip, TIKTOK_PROFILE)
        assert result is None

    def test_to_dict(self):
        orch = RenderOrchestrator()
        d = orch.to_dict()
        assert d["ffmpeg_bin"] == "ffmpeg"

    def test_render_clip_no_source_path(self, tmp_path: Path):
        orch = RenderOrchestrator()
        clip = EditableClip.from_clip_candidate(
            clip_id="c1", video_id="v1", start_time=0.0, end_time=5.0,
        )
        # Source doesn't exist, so _execute_ffmpeg will raise FileNotFoundError
        result = orch.render_clip(
            source_path=str(tmp_path / "nonexistent.mp4"),
            clip=clip,
            export_profile=TIKTOK_PROFILE,
        )
        assert not result.success
        assert result.clip_id == "c1"


class TestDefaultOrchestrator:
    def test_default_exists(self):
        assert default_render_orchestrator is not None
        assert isinstance(default_render_orchestrator, RenderOrchestrator)
