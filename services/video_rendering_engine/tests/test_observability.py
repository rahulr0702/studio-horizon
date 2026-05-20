"""
Tests for rendering observability — metrics collection and diagnostics.
"""

from __future__ import annotations

from services.video_rendering_engine.observability.metrics import (
    ClipRenderTelemetry,
    RenderProfileAggregate,
    RenderMetricsCollector,
    default_render_metrics,
    RenderTelemetry,
)
from services.video_rendering_engine.observability.diagnostics import (
    RenderFailure,
    RenderDiagnostics,
)


class TestClipRenderTelemetry:
    def test_defaults(self):
        t = ClipRenderTelemetry(clip_id="c1", video_id="v1", profile_name="tiktok")
        assert t.clip_id == "c1"
        assert t.video_id == "v1"
        assert t.profile_name == "tiktok"
        assert t.total_duration_ms == 0.0

    def test_to_dict(self):
        t = ClipRenderTelemetry(clip_id="c1", video_id="v1", profile_name="tiktok")
        d = t.to_dict()
        assert d["clip_id"] == "c1"


class TestRenderProfileAggregate:
    def test_defaults(self):
        a = RenderProfileAggregate(profile_name="test")
        assert a.total_renders == 0
        assert a.avg_duration_ms == 0.0
        assert a.success_rate == 1.0

    def test_merge_success(self):
        a = RenderProfileAggregate(profile_name="test")
        t = ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="test",
            total_duration_ms=1000.0, output_size_bytes=50000,
            success=True,
        )
        a.merge(t)
        assert a.total_renders == 1
        assert a.total_success == 1
        assert a.total_failures == 0
        assert a.total_duration_ms == 1000.0

    def test_merge_failure(self):
        a = RenderProfileAggregate(profile_name="test")
        t = ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="test",
            success=False,
        )
        a.merge(t)
        assert a.total_renders == 1
        assert a.total_success == 0
        assert a.total_failures == 1
        assert a.success_rate == 0.0

    def test_merge_multiple(self):
        a = RenderProfileAggregate(profile_name="test")
        for i in range(3):
            a.merge(ClipRenderTelemetry(
                clip_id=f"c{i}", video_id="v1", profile_name="test",
                total_duration_ms=1000.0, success=True,
            ))
        assert a.total_renders == 3
        assert a.avg_duration_ms == 1000.0

    def test_to_dict(self):
        a = RenderProfileAggregate(profile_name="test")
        d = a.to_dict()
        assert d["profile_name"] == "test"


class TestRenderMetricsCollector:
    def test_record_and_retrieve(self):
        mc = RenderMetricsCollector()
        t = ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="tiktok",
            total_duration_ms=500.0, success=True,
        )
        mc.record_render(t)
        agg = mc.get_profile_metrics("tiktok")
        assert agg is not None
        assert agg.total_renders == 1

    def test_multiple_profiles(self):
        mc = RenderMetricsCollector()
        mc.record_render(ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="tiktok",
            total_duration_ms=100.0, success=True,
        ))
        mc.record_render(ClipRenderTelemetry(
            clip_id="c2", video_id="v1", profile_name="youtube_shorts",
            total_duration_ms=200.0, success=False,
        ))
        all_metrics = mc.all_profile_metrics()
        assert "tiktok" in all_metrics
        assert "youtube_shorts" in all_metrics

    def test_global_summary(self):
        mc = RenderMetricsCollector()
        mc.record_render(ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="tiktok",
            total_duration_ms=100.0, success=True,
        ))
        mc.record_render(ClipRenderTelemetry(
            clip_id="c2", video_id="v1", profile_name="tiktok",
            total_duration_ms=200.0, success=False,
        ))
        summary = mc.global_summary()
        assert summary["total_renders"] == 2
        assert summary["total_success"] == 1
        assert summary["total_failures"] == 1
        assert summary["success_rate"] == 0.5

    def test_get_nonexistent_profile(self):
        mc = RenderMetricsCollector()
        assert mc.get_profile_metrics("nope") is None

    def test_reset(self):
        mc = RenderMetricsCollector()
        mc.record_render(ClipRenderTelemetry(
            clip_id="c1", video_id="v1", profile_name="tiktok",
            success=True,
        ))
        mc.reset()
        assert mc.get_profile_metrics("tiktok") is None
        assert mc.global_summary()["total_renders"] == 0

    def test_recent_renders_capped(self):
        mc = RenderMetricsCollector()
        for i in range(1005):
            mc.record_render(ClipRenderTelemetry(
                clip_id=f"c{i}", video_id="v1", profile_name="tiktok",
                success=True,
            ))
        assert len(mc._recent_renders) <= 1000


class TestRenderTelemetryContextManager:
    def test_context_records_metrics(self):
        # Records to default_render_metrics
        from services.video_rendering_engine.observability.metrics import (
            default_render_metrics,
        )
        with RenderTelemetry(
            clip_id="ctx_test", video_id="v1", profile_name="test_ctx",
        ) as tele:
            tele.ffmpeg_duration_ms = 500.0
            tele.success = True
            tele.output_size_bytes = 100000

        agg = default_render_metrics.get_profile_metrics("test_ctx")
        assert agg is not None
        assert agg.total_renders == 1
        # Cleanup
        default_render_metrics.reset()


class TestRenderFailure:
    def test_defaults(self):
        f = RenderFailure(clip_id="c1", video_id="v1", error_message="failed")
        assert f.clip_id == "c1"
        assert f.error_message == "failed"
        assert f.ffmpeg_returncode is None

    def test_to_dict(self):
        f = RenderFailure(
            clip_id="c1", video_id="v1",
            error_message="FFmpeg error",
            ffmpeg_returncode=1,
        )
        d = f.to_dict()
        assert d["error_message"] == "FFmpeg error"
        assert d["ffmpeg_returncode"] == 1


class TestRenderDiagnostics:
    def test_capture_failure(self):
        diag = RenderDiagnostics()
        f = diag.capture_failure(
            clip_id="c1", video_id="v1",
            error_message="Encode failed",
            ffmpeg_returncode=1,
        )
        assert f.ffmpeg_returncode == 1
        assert diag.failure_count() == 1

    def test_recent_failures(self):
        diag = RenderDiagnostics()
        for i in range(10):
            diag.capture_failure(
                clip_id=f"c{i}", video_id="v1",
                error_message=f"error_{i}",
            )
        recent = diag.recent_failures(limit=3)
        assert len(recent) == 3

    def test_failure_cap(self):
        diag = RenderDiagnostics()
        for i in range(600):
            diag.capture_failure(
                clip_id=f"c{i}", video_id="v1",
                error_message=f"err_{i}",
            )
        assert diag.failure_count() == 600
        assert len(diag._failures) == 500  # capped at 500

    def test_to_dict(self):
        diag = RenderDiagnostics()
        diag.capture_failure(
            clip_id="c1", video_id="v1", error_message="fail",
        )
        d = diag.to_dict()
        assert d["total_failures"] == 1
        assert len(d["recent"]) == 1
