"""Tests for Rendering Engine domain models."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from services.rendering_engine.models import (
    RenderedClip,
    RenderingLayer,
    RenderJobState,
    RenderProfile,
    RenderResult,
    RenderStatistics,
    RenderMetadata,
    RenderArtifacts,
)


class TestRenderJobState:
    def test_terminal_states(self):
        assert RenderJobState.COMPLETED.is_terminal
        assert RenderJobState.FAILED.is_terminal
        assert RenderJobState.PARTIAL.is_terminal
        assert RenderJobState.CANCELLED.is_terminal
        assert not RenderJobState.PENDING.is_terminal
        assert not RenderJobState.PREPARING.is_terminal
        assert not RenderJobState.RENDERING.is_terminal

    def test_active_states(self):
        assert RenderJobState.PREPARING.is_active
        assert RenderJobState.RENDERING.is_active
        assert not RenderJobState.PENDING.is_active
        assert not RenderJobState.COMPLETED.is_active
        assert not RenderJobState.FAILED.is_active


class TestRenderProfile:
    def test_defaults(self):
        p = RenderProfile()
        assert p.name == "default"
        assert p.encoding_profile_name == "master"
        assert not p.overwrite_existing
        assert p.ffmpeg_bin == "ffmpeg"
        assert p.ffprobe_bin == "ffprobe"
        assert p.render_timeout == 600
        assert p.max_retries == 2
        assert p.retry_delay == 1.0

    def test_custom_values(self):
        p = RenderProfile(
            name="fast",
            encoding_profile_name="tiktok",
            overwrite_existing=True,
            render_timeout=120,
            max_retries=0,
        )
        assert p.name == "fast"
        assert p.encoding_profile_name == "tiktok"
        assert p.overwrite_existing
        assert p.render_timeout == 120
        assert p.max_retries == 0

    def test_validation(self):
        with pytest.raises(ValidationError):
            RenderProfile(render_timeout=0)
        with pytest.raises(ValidationError):
            RenderProfile(max_retries=-1)


class TestRenderMetadata:
    def test_minimal(self):
        m = RenderMetadata(
            source_path="/tmp/video.mp4",
            source_duration=120.0,
            encoding_profile="master",
        )
        assert m.source_path == "/tmp/video.mp4"
        assert m.source_duration == 120.0
        assert not m.has_video
        assert not m.has_audio

    def test_full(self):
        m = RenderMetadata(
            source_path="/tmp/video.mp4",
            source_duration=120.0,
            source_size_bytes=50000000,
            source_width=1920,
            source_height=1080,
            source_codec="h264",
            source_fps=30.0,
            has_video=True,
            has_audio=True,
            encoding_profile="master",
        )
        assert m.source_width == 1920
        assert m.source_fps == 30.0

    def test_validation(self):
        with pytest.raises(ValidationError):
            RenderMetadata(
                source_path="/tmp/v.mp4",
                source_duration=-1.0,
                encoding_profile="master",
            )


class TestRenderedClip:
    def test_minimal_success(self):
        c = RenderedClip(
            candidate_id="clip_001",
            video_id="vid_abc",
            refined_start=10.0,
            refined_end=20.0,
            output_path="/tmp/clip_001_master.mp4",
            output_size_bytes=1000000,
            output_duration=10.0,
            encoding_profile="master",
            ffmpeg_command="ffmpeg -i in.mp4 out.mp4",
            rendering_duration_ms=5000.0,
            ffmpeg_duration_ms=4800.0,
            success=True,
        )
        assert c.candidate_id == "clip_001"
        assert c.refined_duration == 10.0
        assert c.duration_delta == 0.0
        assert c.compression_ratio == 100000.0
        assert not c.had_subtitles
        assert not c.had_crop

    def test_failure(self):
        c = RenderedClip(
            candidate_id="clip_002",
            video_id="vid_abc",
            refined_start=5.0,
            refined_end=15.0,
            output_path="",
            output_size_bytes=0,
            output_duration=0.0,
            encoding_profile="master",
            ffmpeg_command="",
            rendering_duration_ms=0.0,
            ffmpeg_duration_ms=0.0,
            success=False,
            error="FFmpeg exited with code 1",
            error_category="permanent",
        )
        assert not c.success
        assert c.error == "FFmpeg exited with code 1"

    def test_skipped(self):
        c = RenderedClip(
            candidate_id="clip_003",
            video_id="vid_abc",
            refined_start=0.0,
            refined_end=5.0,
            output_path="/tmp/clip_003.mp4",
            output_size_bytes=500000,
            output_duration=5.0,
            encoding_profile="master",
            ffmpeg_command="",
            rendering_duration_ms=0.0,
            ffmpeg_duration_ms=0.0,
            success=True,
            warnings=["Output already exists — skipped"],
        )
        assert c.success
        assert "skipped" in c.warnings[0]
        assert c.compression_ratio == 100000.0

    def test_compression_ratio_duration_zero(self):
        c = RenderedClip(
            candidate_id="clip_004",
            video_id="vid_abc",
            refined_start=0.0,
            refined_end=0.0,
            output_path="/tmp/c.mp4",
            output_size_bytes=1000,
            output_duration=0.0,
            encoding_profile="master",
            ffmpeg_command="",
            rendering_duration_ms=0.0,
            ffmpeg_duration_ms=0.0,
            success=True,
        )
        assert c.compression_ratio is None

    def test_warnings_list(self):
        c = RenderedClip(
            candidate_id="clip_005",
            video_id="v",
            refined_start=0.0,
            refined_end=10.0,
            output_path="/tmp/c.mp4",
            output_size_bytes=1000,
            output_duration=2.0,
            encoding_profile="master",
            ffmpeg_command="",
            rendering_duration_ms=0.0,
            ffmpeg_duration_ms=0.0,
            success=True,
            warnings=["Short duration", "No audio"],
        )
        assert len(c.warnings) == 2

    def test_validation(self):
        with pytest.raises(ValidationError):
            RenderedClip(
                candidate_id="c",
                video_id="v",
                refined_start=-1.0,
                refined_end=5.0,
                output_path="",
                output_size_bytes=0,
                output_duration=0.0,
                encoding_profile="master",
                ffmpeg_command="",
                rendering_duration_ms=0.0,
                ffmpeg_duration_ms=0.0,
                success=True,
            )


class TestRenderStatistics:
    def test_defaults(self):
        s = RenderStatistics()
        assert s.total_requested == 0
        assert s.total_rendered == 0
        assert s.total_failed == 0
        assert s.total_skipped == 0
        assert s.success_rate == 0.0

    def test_full_success(self):
        s = RenderStatistics(
            total_requested=10,
            total_rendered=10,
            total_failed=0,
            total_skipped=0,
            total_duration_ms=100000.0,
            total_output_bytes=50000000,
            total_rendering_duration_ms=30000.0,
            average_rendering_duration_ms=3000.0,
            average_output_bytes=5000000,
            success_rate=1.0,
            output_directory="/tmp/rendered",
        )
        assert s.success_rate == 1.0
        assert s.average_rendering_duration_ms == 3000.0

    def test_partial_failure(self):
        s = RenderStatistics(
            total_requested=5,
            total_rendered=3,
            total_failed=2,
            total_skipped=0,
            total_duration_ms=30000.0,
            total_output_bytes=15000000,
            total_rendering_duration_ms=20000.0,
            average_rendering_duration_ms=4000.0,
            average_output_bytes=5000000,
            success_rate=0.6,
            output_directory="/tmp/rendered",
        )
        assert s.success_rate == 0.6

    def test_serialization(self):
        s = RenderStatistics(
            total_requested=1, total_rendered=1,
            total_duration_ms=5000.0, total_output_bytes=1000000,
            total_rendering_duration_ms=5000.0,
            average_rendering_duration_ms=5000.0,
            average_output_bytes=1000000,
            success_rate=1.0,
            output_directory="/tmp/r",
        )
        d = s.model_dump(mode="json")
        assert d["success_rate"] == 1.0
        assert d["total_rendered"] == 1


class TestRenderArtifacts:
    def test_defaults(self):
        a = RenderArtifacts(output_directory="/tmp/r")
        assert a.clip_count == 0
        assert a.total_size_bytes == 0
        assert a.clip_files == []

    def test_with_clips(self):
        a = RenderArtifacts(
            output_directory="/tmp/r",
            clip_count=3,
            total_size_bytes=3000000,
            clip_files=["/tmp/r/c1.mp4", "/tmp/r/c2.mp4", "/tmp/r/c3.mp4"],
        )
        assert len(a.clip_files) == 3
        assert a.clip_count == 3


class TestRenderResult:
    def test_success(self):
        r = RenderResult(
            success=True,
            video_id="vid_abc",
            total_rendered=5,
        )
        assert r.success
        assert r.total_rendered == 5
        assert r.total_failed == 0
        assert r.error is None

    def test_failure(self):
        r = RenderResult(
            success=False,
            video_id="vid_abc",
            total_rendered=0,
            total_failed=3,
            error="3 clips failed",
        )
        assert not r.success
        assert r.error == "3 clips failed"

    def test_with_rendered_clips(self):
        clips = [
            RenderedClip(
                candidate_id=f"c{i}",
                video_id="v",
                refined_start=float(i),
                refined_end=float(i + 5),
                output_path=f"/tmp/c{i}.mp4",
                output_size_bytes=1000000,
                output_duration=5.0,
                encoding_profile="master",
                ffmpeg_command="",
                rendering_duration_ms=0.0,
                ffmpeg_duration_ms=0.0,
                success=True,
            )
            for i in range(3)
        ]
        r = RenderResult(
            success=True,
            video_id="v",
            total_rendered=3,
            rendered_clips=clips,
        )
        assert len(r.rendered_clips) == 3
        assert r.rendered_clips[0].candidate_id == "c0"

    def test_serialization(self):
        r = RenderResult(success=True, video_id="v", total_rendered=1)
        d = r.model_dump(mode="json")
        assert d["success"]
        assert d["video_id"] == "v"


class TestRenderingLayer:
    def test_minimal(self):
        layer = RenderingLayer(video_id="vid_abc")
        assert layer.video_id == "vid_abc"
        assert layer.schema_version == 1
        assert layer.engine_version == "1.0"
        assert layer.rendered_clips == []
        assert layer.statistics is None
        assert layer.artifacts is None
        assert layer.elapsed_seconds is None
        assert layer.generated_at is not None

    def test_with_clips(self):
        clips = [
            RenderedClip(
                candidate_id="c1",
                video_id="v",
                refined_start=0.0,
                refined_end=10.0,
                output_path="/tmp/c1.mp4",
                output_size_bytes=1000000,
                output_duration=10.0,
                encoding_profile="master",
                ffmpeg_command="ffmpeg ...",
                rendering_duration_ms=5000.0,
                ffmpeg_duration_ms=4800.0,
                success=True,
            )
        ]
        stats = RenderStatistics(
            total_requested=1, total_rendered=1,
            total_duration_ms=10000.0, total_output_bytes=1000000,
            total_rendering_duration_ms=5000.0,
            average_rendering_duration_ms=5000.0,
            average_output_bytes=1000000,
            success_rate=1.0,
            output_directory="/tmp/r",
        )
        artifacts = RenderArtifacts(
            output_directory="/tmp/r",
            clip_count=1,
            total_size_bytes=1000000,
            clip_files=["/tmp/r/c1.mp4"],
        )
        layer = RenderingLayer(
            video_id="v",
            rendered_clips=clips,
            statistics=stats,
            artifacts=artifacts,
            elapsed_seconds=5.0,
        )
        assert len(layer.rendered_clips) == 1
        assert layer.statistics.total_rendered == 1
        assert layer.artifacts.clip_count == 1
        assert layer.elapsed_seconds == 5.0

    def test_serialization_roundtrip(self):
        layer = RenderingLayer(video_id="v")
        d = layer.model_dump(mode="json")
        restored = RenderingLayer.model_validate(d)
        assert restored.video_id == "v"
        assert restored.schema_version == 1

    def test_validation(self):
        with pytest.raises(ValidationError):
            RenderingLayer()
