"""
Tests for render job contracts and state machine.
"""

from __future__ import annotations

from datetime import datetime

from services.video_rendering_engine.contracts.render_job import (
    RenderJobState,
    RenderJobStatus,
    RenderJobRequest,
    RenderJobResult,
)


class TestRenderJobState:
    def test_terminal_states(self):
        assert RenderJobState.COMPLETED.is_terminal
        assert RenderJobState.FAILED.is_terminal
        assert RenderJobState.PARTIAL.is_terminal
        assert RenderJobState.CANCELLED.is_terminal
        assert not RenderJobState.PENDING.is_terminal
        assert not RenderJobState.QUEUED.is_terminal

    def test_active_states(self):
        assert RenderJobState.QUEUED.is_active
        assert RenderJobState.PREPARING.is_active
        assert RenderJobState.RENDERING.is_active
        assert not RenderJobState.COMPLETED.is_active
        assert not RenderJobState.PENDING.is_active


class TestRenderJobStatus:
    def test_defaults(self):
        s = RenderJobStatus(job_id="job_001", video_id="vid_abc")
        assert s.job_id == "job_001"
        assert s.video_id == "vid_abc"
        assert s.state == RenderJobState.PENDING
        assert s.clip_count == 0
        assert s.clips_rendered == 0
        assert s.error_message is None

    def test_duration_seconds(self):
        s = RenderJobStatus(job_id="j", video_id="v", duration_ms=5000.0)
        assert s.duration_seconds == 5.0

    def test_duration_seconds_none(self):
        s = RenderJobStatus(job_id="j", video_id="v")
        assert s.duration_seconds is None

    def test_to_dict(self):
        s = RenderJobStatus(job_id="j", video_id="v")
        d = s.to_dict()
        assert d["job_id"] == "j"
        assert d["state"] == "pending"


class TestRenderJobRequest:
    def test_minimal_request(self):
        r = RenderJobRequest(video_id="vid")
        assert r.video_id == "vid"
        assert r.clip_ids == []
        assert r.editable_clips == []
        assert r.export_profile_name == "default"
        assert not r.force_rerender

    def test_with_clip_ids(self):
        r = RenderJobRequest(
            video_id="vid",
            clip_ids=["clip_1", "clip_2"],
            export_profile_name="tiktok",
        )
        assert len(r.clip_ids) == 2
        assert r.export_profile_name == "tiktok"

    def test_to_dict(self):
        r = RenderJobRequest(video_id="vid")
        d = r.to_dict()
        assert d["video_id"] == "vid"


class TestRenderJobResult:
    def test_success_result(self):
        r = RenderJobResult(
            success=True,
            video_id="vid",
            job_id="job_001",
            rendered_count=3,
            duration_ms=15000.0,
            output_files=["clip1.mp4", "clip2.mp4"],
        )
        assert r.success
        assert r.rendered_count == 3
        assert len(r.output_files) == 2

    def test_failure_result(self):
        r = RenderJobResult(
            success=False,
            video_id="vid",
            job_id="job_001",
            error="FFmpeg exited with code 1",
        )
        assert not r.success
        assert r.error == "FFmpeg exited with code 1"

    def test_to_dict(self):
        r = RenderJobResult(success=True, video_id="v", job_id="j")
        d = r.to_dict()
        assert d["success"]
        assert d["state"] == "completed"
