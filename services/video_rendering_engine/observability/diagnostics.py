"""
Render failure diagnostics — structured error capture and analysis.

Provides detailed diagnostics for render failures including
FFmpeg exit codes, stderr parsing, file system checks, and
configuration snapshots.

Future:
  - FFmpeg stderr pattern matching for known errors
  - GPU encoder failure detection
  - Storage space checks before rendering
  - Source file integrity verification
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


@dataclass
class RenderFailure:
    """
    Structured failure record for a render attempt.

    Captures all relevant context for debugging and retry decisions.
    """

    clip_id: str
    video_id: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    error_message: str = ""
    ffmpeg_returncode: Optional[int] = None
    ffmpeg_stderr: Optional[str] = None
    source_path: Optional[str] = None
    output_path: Optional[str] = None
    profile_name: Optional[str] = None
    command: Optional[list[str]] = None
    source_exists: bool = False
    source_size_bytes: Optional[int] = None
    disk_free_bytes: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "video_id": self.video_id,
            "timestamp": self.timestamp.isoformat(),
            "error_message": self.error_message,
            "ffmpeg_returncode": self.ffmpeg_returncode,
            "ffmpeg_stderr": (self.ffmpeg_stderr or "")[:500],
            "source_path": self.source_path,
            "output_path": self.output_path,
            "profile_name": self.profile_name,
            "source_exists": self.source_exists,
            "disk_free_bytes": self.disk_free_bytes,
        }


class RenderDiagnostics:
    """
    Diagnostics collector for render failures.

    Gathers system state at failure time for debugging and monitoring.
    """

    def __init__(self) -> None:
        self._failures: list[RenderFailure] = []
        self._total_count: int = 0

    def capture_failure(
        self,
        clip_id: str,
        video_id: str,
        error_message: str,
        ffmpeg_returncode: Optional[int] = None,
        ffmpeg_stderr: Optional[str] = None,
        source_path: Optional[str] = None,
        output_path: Optional[str] = None,
        profile_name: Optional[str] = None,
        command: Optional[list[str]] = None,
    ) -> RenderFailure:
        """Capture a render failure with system diagnostics."""
        failure = RenderFailure(
            clip_id=clip_id,
            video_id=video_id,
            error_message=error_message,
            ffmpeg_returncode=ffmpeg_returncode,
            ffmpeg_stderr=ffmpeg_stderr,
            source_path=source_path,
            output_path=output_path,
            profile_name=profile_name,
            command=command,
        )

        # System diagnostics
        if source_path:
            p = Path(source_path)
            failure.source_exists = p.exists()
            if p.exists():
                failure.source_size_bytes = p.stat().st_size

        try:
            import shutil
            usage = shutil.disk_usage(Path(source_path or ".").anchor)
            failure.disk_free_bytes = usage.free
        except Exception:
            pass

        self._total_count += 1
        self._failures.append(failure)
        if len(self._failures) > 500:
            self._failures = self._failures[-500:]

        return failure

    def recent_failures(self, limit: int = 50) -> list[RenderFailure]:
        return self._failures[-limit:]

    def failure_count(self) -> int:
        return self._total_count

    def to_dict(self, limit: int = 50) -> dict[str, Any]:
        return {
            "total_failures": len(self._failures),
            "recent": [f.to_dict() for f in self._failures[-limit:]],
        }
