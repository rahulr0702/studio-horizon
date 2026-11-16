"""services/rendering_engine/engine.py

V2 Rendering Engine — Studio Horizon's first physical execution module.

Consumes VideoBrain + BoundaryRefinementLayer and produces finished
video clips by extracting refined boundaries from the source video.

This is NOT an FFmpeg wrapper. It is a production rendering pipeline
that reuses V1 infrastructure internally:
  - RenderCommandBuilder.for_clip() for FFmpeg command construction
  - ExportProfile + profile registry for encoding configuration
  - Temp file + atomic move for output safety
  - ffprobe for input probing and output validation

Design:
  - Stateless: all configuration is in RenderProfile.
  - Batch: processes all refined clips in one invocation.
  - Idempotent: skips clips with existing output files.
  - Observable: every clip has full execution details.
  - Recoverable: partial failures produce partial results, not crashes.
  - Extensible: future captions/crop/transitions add pipeline stages.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from services.boundary_refinement.models import (
    BoundaryRefinementLayer,
    RefinedClip,
)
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
from services.video_intelligence_graph.models import VideoBrain


# ── FFmpeg execution utilities (standalone, reused from V1 patterns) ───────


def execute_ffmpeg(
    cmd: list[str],
    timeout: int = 600,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Execute an FFmpeg command with hard timeout and process kill.

    Returns dict with success, error, returncode, stderr.
    """
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            if proc.returncode != 0:
                return {
                    "success": False,
                    "error": f"FFmpeg exited with code {proc.returncode}",
                    "returncode": proc.returncode,
                    "stderr": stderr or "",
                    "stdout": (stdout or "")[:500],
                }
            return {"success": True, "returncode": 0, "stderr": stderr or ""}
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
            sout, serr = (
                (proc.stdout.read() if proc.stdout else ""),
                (proc.stderr.read() if proc.stderr else ""),
            )
            return {
                "success": False,
                "error": f"FFmpeg timed out after {timeout}s and was killed",
                "returncode": -9,
                "stderr": serr or "",
            }
    except FileNotFoundError:
        return {
            "success": False,
            "error": f"FFmpeg binary not found: {ffmpeg_bin}",
            "returncode": -1,
            "stderr": "",
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "returncode": -1,
            "stderr": "",
        }


def probe_media(path: str, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Probe a media file with ffprobe and return metadata."""
    try:
        result = subprocess.run(
            [
                ffprobe_bin, "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return {"error": f"ffprobe failed: {result.stderr[:300]}"}
        probe = json.loads(result.stdout)
        fmt = probe.get("format", {})
        streams = probe.get("streams", [])
        video_streams = [s for s in streams if s.get("codec_type") == "video"]
        audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
        vs = video_streams[0] if video_streams else {}
        fps = None
        if vs.get("r_frame_rate"):
            try:
                num, den = vs["r_frame_rate"].split("/")
                fps = float(num) / float(den) if float(den) > 0 else None
            except (ValueError, ZeroDivisionError):
                pass
        return {
            "duration": float(fmt.get("duration", 0)),
            "size_bytes": int(fmt.get("size", 0)),
            "width": vs.get("width"),
            "height": vs.get("height"),
            "codec": vs.get("codec_name"),
            "fps": fps,
            "has_video": len(video_streams) > 0,
            "has_audio": len(audio_streams) > 0,
        }
    except json.JSONDecodeError:
        return {"error": "ffprobe output is not valid JSON"}
    except Exception as exc:
        return {"error": str(exc)}


def validate_output(path: str, ffprobe_bin: str = "ffprobe") -> dict[str, Any]:
    """Validate a rendered output file with ffprobe."""
    try:
        result = subprocess.run(
            [
                ffprobe_bin, "-v", "quiet", "-print_format", "json",
                "-show_format", "-show_streams", path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            return {"valid": False, "error": f"ffprobe failed: {result.stderr[:500]}"}
        probe = json.loads(result.stdout)
        fmt = probe.get("format", {})
        duration = float(fmt.get("duration", 0))
        size = int(fmt.get("size", 0))
        streams = probe.get("streams", [])
        has_video = any(s.get("codec_type") == "video" for s in streams)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        return {
            "valid": True,
            "duration": duration,
            "size_bytes": size,
            "has_video": has_video,
            "has_audio": has_audio,
            "streams": len(streams),
        }
    except json.JSONDecodeError:
        return {"valid": False, "error": "ffprobe output is not valid JSON"}
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def classify_error(returncode: int, stderr: str) -> str:
    """Classify an FFmpeg error category for retry decisions."""
    low = stderr.lower()
    if returncode == -9 or "killed" in low or "terminated" in low:
        return "timeout"
    if "no such file" in low or "cannot open" in low:
        return "invalid_media"
    if "invalid data" in low or "invalid argument" in low:
        return "invalid_media"
    if "unknown encoder" in low or "codec" in low:
        return "permanent"
    if "no space" in low or "disk full" in low:
        return "disk_space"
    if "connection" in low or "timed out" in low:
        return "transient"
    if returncode in (1, 2, 127, 134, 139):
        return "permanent"
    return "transient"


def build_ffmpeg_command(
    source_path: str,
    output_path: str,
    start_time: float,
    end_time: float,
    profile: Any,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build FFmpeg command for clean clip extraction.

    Sprint 1: simple trim + scale-to-fill, no subtitles, no crop.
    Future: filter graph grows as captions/crop/transitions are added.
    """
    duration = max(end_time - start_time, 0.001)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel", "error",
        "-ss", str(start_time),
        "-i", source_path,
        "-t", str(duration),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-c:v", profile.codec_settings.video_codec,
        "-preset", profile.codec_settings.preset,
    ]
    if profile.codec_settings.crf is not None:
        cmd.extend(["-crf", str(profile.codec_settings.crf)])
    cmd.extend(["-b:v", profile.codec_settings.video_bitrate])
    if profile.codec_settings.max_video_bitrate:
        cmd.extend(["-maxrate", profile.codec_settings.max_video_bitrate])
    cmd.extend([
        "-c:a", profile.codec_settings.audio_codec,
        "-b:a", profile.codec_settings.audio_bitrate,
        "-ar", str(profile.codec_settings.audio_sample_rate),
        "-ac", str(profile.codec_settings.audio_channels),
        "-pix_fmt", profile.codec_settings.pixel_format,
        "-r", str(profile.fps),
    ])
    cmd.extend(["-movflags", "+faststart"])
    cmd.append(output_path)
    return cmd


# ── Rendering Engine ─────────────────────────────────────────────────────────


class RenderingEngine:
    """V2 Rendering Engine — stateless, batch-capable, production-grade.

    Consumes:
      - VideoBrain (with boundary_refinement layer populated)
      - source_path (path to the source video file)
      - RenderProfile (configuration)

    Produces:
      - RenderingLayer (VIG contract with all rendered clips)

    Reuses V1 infrastructure:
      - ExportProfile (contracts.export_profile)
      - ProfileRegistry (profiles.registry)
      - RenderStorage path conventions (storage.integration)
    """

    def __init__(self, config: Optional[RenderProfile] = None) -> None:
        self._config = config or RenderProfile()

    @property
    def config(self) -> RenderProfile:
        return self._config

    def render(
        self,
        brain: VideoBrain,
        source_path: str,
        encoding_profile: Optional[Any] = None,
        output_dir: Optional[str] = None,
    ) -> RenderingLayer:
        """Execute the complete rendering plan for a video.

        Args:
            brain: VideoBrain with populated boundary_refinement layer.
            source_path: Path to source video file.
            encoding_profile: ExportProfile for encoding (default: master).
            output_dir: Override output directory.

        Returns:
            RenderingLayer with all rendered clips and statistics.
        """
        start_time = time.monotonic()
        video_id = brain.video_id

        # Validate input
        if brain.boundary_refinement is None:
            raise ValueError(
                f"VideoBrain for {video_id} has no boundary_refinement layer. "
                "Run Boundary Refinement Engine before Rendering Engine."
            )

        boundary_layer: BoundaryRefinementLayer = brain.boundary_refinement
        refined_clips = boundary_layer.refined_clips
        if not refined_clips:
            raise ValueError(
                f"BoundaryRefinementLayer for {video_id} has no refined_clips."
            )

        # Resolve encoding profile
        profile = encoding_profile or self._resolve_default_profile(
            self._config.encoding_profile_name
        )

        # Probe source
        source_meta = probe_media(source_path, self._config.ffprobe_bin)
        if source_meta.get("error"):
            raise RuntimeError(f"Source probe failed: {source_meta['error']}")
        source_duration = source_meta.get("duration", 0)

        # Resolve output directory
        out_dir = Path(
            output_dir or self._config.output_directory or "rendered_clips"
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        rendered_clips: list[RenderedClip] = []
        total_rendered = 0
        total_failed = 0
        total_skipped = 0
        total_duration_ms = 0.0
        total_output_bytes = 0
        total_rendering_ms = 0.0

        for rc in refined_clips:
            clip_start = time.monotonic()
            clip_result = self._render_single_clip(
                refined_clip=rc,
                source_path=source_path,
                source_duration=source_duration,
                profile=profile,
                output_dir=out_dir,
                profile_name=self._config.encoding_profile_name,
            )
            clip_elapsed = (time.monotonic() - clip_start) * 1000

            rendered_clips.append(clip_result)
            if clip_result.success:
                was_skipped = any(
                    "skipped" in w.lower() for w in clip_result.warnings
                )
                if was_skipped:
                    total_skipped += 1
                else:
                    total_rendered += 1
                    total_output_bytes += clip_result.output_size_bytes
                    total_duration_ms += clip_result.output_duration * 1000
            else:
                total_failed += 1
            total_rendering_ms += clip_elapsed

        # Build statistics
        total_requested = len(refined_clips)
        stats = RenderStatistics(
            total_requested=total_requested,
            total_rendered=total_rendered,
            total_failed=total_failed,
            total_skipped=total_skipped,
            total_duration_ms=total_duration_ms,
            total_output_bytes=total_output_bytes,
            total_rendering_duration_ms=total_rendering_ms,
            average_rendering_duration_ms=(
                total_rendering_ms / total_requested if total_requested > 0 else 0.0
            ),
            average_output_bytes=(
                total_output_bytes / total_rendered if total_rendered > 0 else 0
            ),
            success_rate=(
                total_rendered / total_requested if total_requested > 0 else 0.0
            ),
            output_directory=str(out_dir),
        )

        # Build artifacts
        artifacts = RenderArtifacts(
            output_directory=str(out_dir),
            clip_count=total_rendered,
            total_size_bytes=total_output_bytes,
            clip_files=[c.output_path for c in rendered_clips if c.success and not any(
                "skipped" in w.lower() for w in c.warnings
            )],
        )

        elapsed = time.monotonic() - start_time

        return RenderingLayer(
            schema_version=1,
            video_id=video_id,
            rendered_clips=rendered_clips,
            statistics=stats,
            artifacts=artifacts,
            engine_version="1.0",
            elapsed_seconds=elapsed,
        )

    def _render_single_clip(
        self,
        refined_clip: RefinedClip,
        source_path: str,
        source_duration: float,
        profile: Any,
        output_dir: Path,
        profile_name: str,
    ) -> RenderedClip:
        """Render a single refined clip to an output file.

        This is the core execution unit. Each clip:
          1. Computes output path
          2. Checks idempotent skip
          3. Executes FFmpeg with temp file
          4. Validates output
          5. Returns RenderedClip record
        """
        cid = refined_clip.candidate_id
        vid = refined_clip.video_id
        refined_start = refined_clip.refined_start
        refined_end = refined_clip.refined_end
        container = profile.container or "mp4"

        output_path = output_dir / f"{cid}_{profile_name}.{container}"
        temp_path = output_dir / f".{cid}_{profile_name}.tmp.{container}"

        # Idempotent skip: output exists and is non-empty
        if not self._config.overwrite_existing:
            if output_path.exists() and output_path.stat().st_size > 0:
                file_size = output_path.stat().st_size
                probe = validate_output(
                    str(output_path), self._config.ffprobe_bin
                )
                out_dur = probe.get("duration", 0.0) if probe.get("valid") else 0.0
                return RenderedClip(
                    candidate_id=cid,
                    video_id=vid,
                    refined_start=refined_start,
                    refined_end=refined_end,
                    output_path=str(output_path),
                    output_size_bytes=file_size,
                    output_duration=out_dur,
                    encoding_profile=profile_name,
                    ffmpeg_command="",
                    rendering_duration_ms=0.0,
                    ffmpeg_duration_ms=0.0,
                    success=True,
                    warnings=["Output already exists — skipped"],
                )

        # Validate clip timestamps against source
        if source_duration > 0:
            if refined_start >= source_duration:
                return RenderedClip(
                    candidate_id=cid,
                    video_id=vid,
                    refined_start=refined_start,
                    refined_end=refined_end,
                    output_path="",
                    output_size_bytes=0,
                    output_duration=0.0,
                    encoding_profile=profile_name,
                    ffmpeg_command="",
                    rendering_duration_ms=0.0,
                    ffmpeg_duration_ms=0.0,
                    success=False,
                    error=(
                        f"Clip start {refined_start}s exceeds "
                        f"source duration {source_duration}s"
                    ),
                    error_category="invalid_media",
                )

        # Build FFmpeg command
        cmd = build_ffmpeg_command(
            source_path=source_path,
            output_path=str(temp_path),
            start_time=refined_start,
            end_time=refined_end,
            profile=profile,
            ffmpeg_bin=self._config.ffmpeg_bin,
        )
        cmd_str = " ".join(cmd)

        # Retry loop
        last_error: Optional[str] = None
        last_category: str = "unknown"
        attempts = 0

        while attempts <= self._config.max_retries:
            if attempts > 0:
                if last_category != "transient":
                    break
                time.sleep(self._config.retry_delay * (2 ** (attempts - 1)))

            attempts += 1
            last_error = None

            render_start = time.monotonic()
            exec_result = execute_ffmpeg(
                cmd, self._config.render_timeout, self._config.ffmpeg_bin
            )
            ffmpeg_elapsed = (time.monotonic() - render_start) * 1000

            if exec_result["success"]:
                # Atomic move: if temp file exists, move to output
                if temp_path.exists():
                    shutil.move(str(temp_path), str(output_path))

                # Determine output file size
                file_size = 0
                if output_path.exists():
                    file_size = output_path.stat().st_size
                if file_size == 0:
                    last_error = f"Rendered output is empty: {output_path}"
                    last_category = "permanent"
                    continue

                # Validate output
                probe = validate_output(
                    str(output_path), self._config.ffprobe_bin
                )
                if not probe.get("valid"):
                    last_error = (
                        f"Output validation failed: {probe.get('error')}"
                    )
                    last_category = "permanent"
                    continue

                if not probe.get("has_video"):
                    last_error = "Rendered output has no video stream"
                    last_category = "permanent"
                    continue

                out_dur = probe.get("duration", 0.0)
                warnings: list[str] = []

                # Duration sanity
                expected_dur = max(refined_end - refined_start, 1.0)
                if out_dur > 0 and out_dur < expected_dur * 0.5:
                    warnings.append(
                        f"Output duration ({out_dur:.2f}s) is significantly "
                        f"shorter than expected ({expected_dur:.2f}s)"
                    )
                if not probe.get("has_audio"):
                    warnings.append("Output has no audio stream")

                return RenderedClip(
                    candidate_id=cid,
                    video_id=vid,
                    refined_start=refined_start,
                    refined_end=refined_end,
                    output_path=str(output_path),
                    output_size_bytes=file_size,
                    output_duration=out_dur,
                    encoding_profile=profile_name,
                    ffmpeg_command=cmd_str,
                    rendering_duration_ms=(time.monotonic() - render_start) * 1000,
                    ffmpeg_duration_ms=ffmpeg_elapsed,
                    success=True,
                    warnings=warnings,
                    retries=attempts - 1,
                )

            # FFmpeg failed
            last_error = exec_result.get("error", "FFmpeg execution failed")
            stderr_snippet = exec_result.get("stderr", "")[:500]
            last_category = classify_error(
                exec_result.get("returncode", -1), stderr_snippet
            )

        # All retries exhausted
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)

        return RenderedClip(
            candidate_id=cid,
            video_id=vid,
            refined_start=refined_start,
            refined_end=refined_end,
            output_path="",
            output_size_bytes=0,
            output_duration=0.0,
            encoding_profile=profile_name,
            ffmpeg_command=cmd_str if attempts > 0 else "",
            rendering_duration_ms=0.0,
            ffmpeg_duration_ms=0.0,
            success=False,
            error=last_error or "Render failed after all retries",
            error_category=last_category,
            retries=attempts - 1,
        )

    def _resolve_default_profile(self, name: str) -> Any:
        """Resolve an ExportProfile by name from the V1 profile registry."""
        from services.video_rendering_engine.profiles.registry import (
            default_profile_registry,
        )

        profile = default_profile_registry.get(name)
        if profile is None:
            raise ValueError(f"Unknown encoding profile: {name}")
        return profile


default_rendering_engine = RenderingEngine()
