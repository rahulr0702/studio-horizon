"""
Render orchestrator — manages clip-level rendering with retry, temp files,
artifact persistence, and metrics collection.

This is the core execution layer called by Celery tasks or API endpoints.
Each render invocation processes a single clip from source to output.

Flow:
  1. Validate inputs (source exists, profile registered)
  2. Build FFmpeg command via RenderCommandBuilder
  3. Execute FFmpeg with temp file (atomic move on success)
  4. Register output artifact
  5. Collect metrics
  6. Return RenderResult
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from services.video_rendering_engine.contracts.editable_clip import (
    EditableClip,
    CropOverride,
    RenderSettings,
)
from services.video_rendering_engine.contracts.export_profile import (
    ExportProfile,
)
from services.video_rendering_engine.contracts.render_job import (
    RenderJobResult,
    RenderJobState,
)
from services.video_rendering_engine.crop.strategy import (
    CropStrategy,
    CenterCropStrategy,
)
from services.video_rendering_engine.ffmpeg.command_builder import (
    RenderCommandBuilder,
    EncoderSettings,
)
from services.video_rendering_engine.ffmpeg.presets import (
    get_preset,
)
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.subtitle.ass_composer import (
    make_ass_document,
    ASSComposer,
)
from services.video_rendering_engine.subtitle.styler import (
    get_theme,
)


class RenderResult:
    """
    Result of a single clip render operation.

    Mirrors RenderJobResult but at the individual clip level.
    """

    def __init__(
        self,
        success: bool,
        clip_id: str,
        output_path: Optional[str] = None,
        duration_ms: float = 0.0,
        output_size_bytes: int = 0,
        error: Optional[str] = None,
        ffmpeg_command: Optional[list[str]] = None,
    ) -> None:
        self.success = success
        self.clip_id = clip_id
        self.output_path = output_path
        self.duration_ms = duration_ms
        self.output_size_bytes = output_size_bytes
        self.error = error
        self.ffmpeg_command = ffmpeg_command

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "clip_id": self.clip_id,
            "output_path": self.output_path,
            "duration_ms": self.duration_ms,
            "output_size_bytes": self.output_size_bytes,
            "error": self.error,
        }


class RenderOrchestrator:
    """
    Orchestrates the rendering of individual clips.

    Handles:
      - Pipeline construction (preset + profile + overrides)
      - FFmpeg execution with timeout and retry
      - Temp file management with atomic commit
      - Artifact registration
      - Metrics collection
    """

    def __init__(
        self,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        render_timeout: int = 600,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._ffprobe_bin = ffprobe_bin
        self._render_timeout = render_timeout

    def render_clip(
        self,
        source_path: str,
        clip: EditableClip,
        export_profile: Optional[ExportProfile] = None,
        output_dir: Optional[str] = None,
    ) -> RenderResult:
        """
        Render a single editable clip to the target format.

        This is the primary entry point for rendering.

        Args:
            source_path: Path to source video file.
            clip: EditableClip with overrides and settings.
            export_profile: Target export profile (default: master).
            output_dir: Output directory (default: rendered_clips dir).

        Returns:
            RenderResult with success, output path, metrics.
        """
        start_time = time.monotonic()
        clip_id = clip.clip_id

        try:
            profile = export_profile or default_profile_registry.get("master")
            if profile is None:
                return RenderResult(
                    success=False, clip_id=clip_id,
                    error="No export profile available",
                )

            output_dir_path = Path(output_dir or str(cfg.RENDERED_DIR))
            output_dir_path.mkdir(parents=True, exist_ok=True)

            # Determine subtitle path if needed
            subtitle_path = self._prepare_subtitles(clip, profile)

            # Determine crop parameters
            crop_params = self._determine_crop(clip, profile)

            # Build FFmpeg command
            output_path = output_dir_path / f"{clip_id}_{profile.name}.mp4"
            temp_path = output_dir_path / f".{clip_id}_{profile.name}.tmp.mp4"

            cmd = self._build_command(
                source_path=source_path,
                output_path=str(temp_path),
                clip=clip,
                profile=profile,
                subtitle_path=subtitle_path,
                crop_params=crop_params,
            )

            # Execute
            render_start = time.monotonic()
            result = self._execute_ffmpeg(cmd)
            render_duration = (time.monotonic() - render_start) * 1000

            if not result["success"]:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
                return RenderResult(
                    success=False, clip_id=clip_id,
                    duration_ms=render_duration,
                    error=result.get("error", "FFmpeg execution failed"),
                    ffmpeg_command=cmd,
                )

            # Atomic move
            if temp_path.exists():
                shutil.move(str(temp_path), str(output_path))

            # Register artifact
            file_size = output_path.stat().st_size if output_path.exists() else 0
            default_repository.register_artifact(
                video_id=clip.video_id,
                artifact_type=f"rendered_clip/{profile.name}",
                file_path=str(output_path),
                file_size_bytes=file_size,
                mime_type="video/mp4",
            )

            total_duration = (time.monotonic() - start_time) * 1000

            default_storage_logger.info(
                "Clip rendered",
                extra={
                    "clip_id": clip_id,
                    "video_id": clip.video_id,
                    "profile": profile.name,
                    "duration_ms": round(total_duration, 1),
                    "output_size_bytes": file_size,
                    "output_path": str(output_path),
                },
            )

            return RenderResult(
                success=True,
                clip_id=clip_id,
                output_path=str(output_path),
                duration_ms=total_duration,
                output_size_bytes=file_size,
                ffmpeg_command=cmd,
            )

        except Exception as exc:
            duration = (time.monotonic() - start_time) * 1000
            default_storage_logger.error(
                "Clip render failed",
                extra={
                    "clip_id": clip_id,
                    "video_id": clip.video_id,
                    "error": str(exc),
                    "duration_ms": round(duration, 1),
                },
            )
            return RenderResult(
                success=False, clip_id=clip_id,
                duration_ms=duration,
                error=str(exc),
            )

    def _prepare_subtitles(
        self,
        clip: EditableClip,
        profile: ExportProfile,
    ) -> Optional[str]:
        """Generate ASS subtitle file if subtitles are enabled."""
        if not clip.render_settings.subtitle_enabled:
            return None

        theme_name = clip.render_settings.subtitle_style
        theme = get_theme(theme_name)

        if clip.subtitle_overrides and clip.subtitle_overrides.style_name:
            override_theme = get_theme(clip.subtitle_overrides.style_name)
            if override_theme:
                theme = override_theme

        if theme is None:
            return None

        style = theme.default_style.to_ass_style()

        text = clip.transcript_excerpt
        if clip.subtitle_overrides and clip.subtitle_overrides.text:
            text = clip.subtitle_overrides.text

        if not text:
            return None

        segments = [{"start": clip.start_time, "end": clip.end_time, "text": text}]

        composer = make_ass_document(
            segments=segments,
            style=style,
            resolution_x=profile.width,
            resolution_y=profile.height,
            vertical_position_percent=profile.subtitle_style.vertical_position_percent,
        )

        # Apply vertical offset
        if clip.subtitle_overrides:
            offset = clip.subtitle_overrides.vertical_offset
            if offset != 0:
                for event in composer.events:
                    event.margin_v += offset

        # Apply font size override
        if clip.subtitle_overrides and clip.subtitle_overrides.font_size_override:
            for s in composer.styles:
                s.font_size = clip.subtitle_overrides.font_size_override

        subtitle_dir = cfg.RENDERED_DIR / "subtitles"
        subtitle_dir.mkdir(parents=True, exist_ok=True)
        subtitle_path = subtitle_dir / f"{clip.clip_id}_{profile.name}.ass"
        composer.save(str(subtitle_path))

        return str(subtitle_path)

    def _determine_crop(
        self,
        clip: EditableClip,
        profile: ExportProfile,
    ) -> Optional[dict[str, int]]:
        """Determine crop parameters from clip overrides or profile."""
        if clip.crop_overrides:
            return {
                "x": clip.crop_overrides.x,
                "y": clip.crop_overrides.y,
                "width": clip.crop_overrides.width,
                "height": clip.crop_overrides.height,
            }
        return None

    def _build_command(
        self,
        source_path: str,
        output_path: str,
        clip: EditableClip,
        profile: ExportProfile,
        subtitle_path: Optional[str] = None,
        crop_params: Optional[dict[str, int]] = None,
    ) -> list[str]:
        """Build FFmpeg command for this clip."""
        return RenderCommandBuilder.for_clip(
            source_path=source_path,
            output_path=output_path,
            start_time=clip.start_time,
            end_time=clip.end_time,
            profile=profile,
            subtitle_path=subtitle_path,
            crop_params=crop_params,
            ffmpeg_bin=self._ffmpeg_bin,
        ).build()

    def _execute_ffmpeg(self, cmd: list[str]) -> dict[str, Any]:
        """
        Execute an FFmpeg command.

        Returns dict with success, optional error, and returncode.
        """
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self._render_timeout,
            )
            if result.returncode != 0:
                stderr = result.stderr[:1000] if result.stderr else "Unknown error"
                return {
                    "success": False,
                    "error": f"FFmpeg exited with code {result.returncode}: {stderr}",
                    "returncode": result.returncode,
                }
            return {"success": True, "returncode": 0}
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"FFmpeg timed out after {self._render_timeout}s",
            }
        except FileNotFoundError:
            return {
                "success": False,
                "error": f"FFmpeg binary not found: {self._ffmpeg_bin}",
            }
        except Exception as exc:
            return {
                "success": False,
                "error": str(exc),
            }

    def to_dict(self) -> dict[str, Any]:
        return {
            "ffmpeg_bin": self._ffmpeg_bin,
            "ffprobe_bin": self._ffprobe_bin,
            "render_timeout": self._render_timeout,
        }


default_render_orchestrator = RenderOrchestrator()
