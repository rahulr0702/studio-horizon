"""
Render-specific metrics collection.

Provides granular instrumentation for the rendering pipeline:
  - Render duration per clip
  - Encoding duration per codec/config
  - Subtitle generation duration
  - FFmpeg filter timing breakdown
  - Output size and bitrate metrics
  - Failure counts and diagnostics

Future:
  - Prometheus metric export
  - Histogram bucketing for render durations
  - Per-profile and per-platform aggregations
  - Distributed tracing integration (OpenTelemetry spans)
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional


@dataclass
class ClipRenderTelemetry:
    """
    Granular telemetry for a single clip render operation.
    """

    clip_id: str
    video_id: str
    profile_name: str
    total_duration_ms: float = 0.0
    ffmpeg_duration_ms: float = 0.0
    subtitle_duration_ms: float = 0.0
    file_io_duration_ms: float = 0.0
    output_size_bytes: int = 0
    output_bitrate_kbps: Optional[float] = None
    success: bool = False
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "video_id": self.video_id,
            "profile_name": self.profile_name,
            "total_duration_ms": self.total_duration_ms,
            "ffmpeg_duration_ms": self.ffmpeg_duration_ms,
            "subtitle_duration_ms": self.subtitle_duration_ms,
            "file_io_duration_ms": self.file_io_duration_ms,
            "output_size_bytes": self.output_size_bytes,
            "output_bitrate_kbps": self.output_bitrate_kbps,
            "success": self.success,
            "error": self.error,
        }


@dataclass
class RenderProfileAggregate:
    """
    Aggregated metrics for a single export profile.
    """

    profile_name: str = ""
    total_renders: int = 0
    total_success: int = 0
    total_failures: int = 0
    total_duration_ms: float = 0.0
    min_duration_ms: float = float("inf")
    max_duration_ms: float = 0.0
    total_output_bytes: int = 0

    @property
    def avg_duration_ms(self) -> float:
        if self.total_renders == 0:
            return 0.0
        return self.total_duration_ms / self.total_renders

    @property
    def success_rate(self) -> float:
        if self.total_renders == 0:
            return 1.0
        return self.total_success / self.total_renders

    def merge(self, telemetry: ClipRenderTelemetry) -> None:
        self.total_renders += 1
        if telemetry.success:
            self.total_success += 1
        else:
            self.total_failures += 1
        self.total_duration_ms += telemetry.total_duration_ms
        self.min_duration_ms = min(self.min_duration_ms, telemetry.total_duration_ms)
        self.max_duration_ms = max(self.max_duration_ms, telemetry.total_duration_ms)
        self.total_output_bytes += telemetry.output_size_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "total_renders": self.total_renders,
            "total_success": self.total_success,
            "total_failures": self.total_failures,
            "avg_duration_ms": round(self.avg_duration_ms, 1),
            "min_duration_ms": round(self.min_duration_ms, 1)
            if self.min_duration_ms != float("inf") else 0.0,
            "max_duration_ms": round(self.max_duration_ms, 1),
            "total_output_bytes": self.total_output_bytes,
            "success_rate": round(self.success_rate, 4),
        }


class RenderMetricsCollector:
    """
    Thread-safe metrics collector for the rendering pipeline.

    Collects per-clip telemetry and per-profile aggregates.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._profiles: dict[str, RenderProfileAggregate] = {}
        self._recent_renders: list[ClipRenderTelemetry] = []

    def record_render(self, telemetry: ClipRenderTelemetry) -> None:
        """Record a single clip render telemetry."""
        with self._lock:
            profile_name = telemetry.profile_name or "unknown"
            if profile_name not in self._profiles:
                self._profiles[profile_name] = RenderProfileAggregate(
                    profile_name=profile_name,
                )
            self._profiles[profile_name].merge(telemetry)
            self._recent_renders.append(telemetry)
            if len(self._recent_renders) > 1000:
                self._recent_renders = self._recent_renders[-1000:]

    def get_profile_metrics(self, profile_name: str) -> Optional[RenderProfileAggregate]:
        with self._lock:
            return self._profiles.get(profile_name)

    def all_profile_metrics(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                name: agg.to_dict()
                for name, agg in self._profiles.items()
            }

    def global_summary(self) -> dict[str, Any]:
        """Aggregate metrics across all profiles."""
        with self._lock:
            total_renders = sum(a.total_renders for a in self._profiles.values())
            total_success = sum(a.total_success for a in self._profiles.values())
            total_failures = sum(a.total_failures for a in self._profiles.values())
            total_duration = sum(a.total_duration_ms for a in self._profiles.values())
            total_output = sum(a.total_output_bytes for a in self._profiles.values())

            return {
                "total_renders": total_renders,
                "total_success": total_success,
                "total_failures": total_failures,
                "success_rate": round(total_success / total_renders, 4)
                if total_renders > 0 else 1.0,
                "total_render_duration_ms": round(total_duration, 1),
                "total_output_bytes": total_output,
                "profiles_count": len(self._profiles),
            }

    def reset(self) -> None:
        with self._lock:
            self._profiles.clear()
            self._recent_renders.clear()


default_render_metrics = RenderMetricsCollector()


# ── Convenience ───────────────────────────────────────────────────────────

class RenderTelemetry:
    """
    Context manager for recording render telemetry.

    Usage:
        with RenderTelemetry(clip_id="abc", video_id="xyz", profile_name="tiktok") as tele:
            # perform render
            tele.ffmpeg_duration_ms = ...
            tele.success = True
    """

    def __init__(
        self,
        clip_id: str,
        video_id: str,
        profile_name: str,
    ) -> None:
        self._telemetry = ClipRenderTelemetry(
            clip_id=clip_id,
            video_id=video_id,
            profile_name=profile_name,
        )
        self._start = 0.0

    @property
    def telemetry(self) -> ClipRenderTelemetry:
        return self._telemetry

    def __enter__(self) -> ClipRenderTelemetry:
        self._start = time.monotonic()
        return self._telemetry

    def __exit__(self, *args: Any) -> None:
        self._telemetry.total_duration_ms = (time.monotonic() - self._start) * 1000
        default_render_metrics.record_render(self._telemetry)
