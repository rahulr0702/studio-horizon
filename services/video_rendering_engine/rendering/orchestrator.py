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
from dataclasses import dataclass, field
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
from services.caption_engine.ass import render_ass
from services.video_rendering_engine.crop.face_detector import FaceDetector
from services.video_rendering_engine.crop.face_framing import face_framing
from services.video_rendering_engine.crop.layout import FILL, FIT_BLUR, choose_layout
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


@dataclass
class SubtitlePreparation:
    """Subtitle file plus explicit timing provenance."""

    path: Optional[str] = None
    timing_source: str = "none"
    event_count: int = 0
    warnings: list[str] = field(default_factory=list)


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
        caption_timing_source: str = "none",
        caption_event_count: int = 0,
        caption_warnings: Optional[list[str]] = None,
    ) -> None:
        self.success = success
        self.clip_id = clip_id
        self.output_path = output_path
        self.duration_ms = duration_ms
        self.output_size_bytes = output_size_bytes
        self.error = error
        self.ffmpeg_command = ffmpeg_command
        self.caption_timing_source = caption_timing_source
        self.caption_event_count = caption_event_count
        self.caption_warnings = list(caption_warnings or [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "clip_id": self.clip_id,
            "output_path": self.output_path,
            "duration_ms": self.duration_ms,
            "output_size_bytes": self.output_size_bytes,
            "error": self.error,
            "caption_timing_source": self.caption_timing_source,
            "caption_event_count": self.caption_event_count,
            "caption_warnings": list(self.caption_warnings),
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

            # Determine subtitle path and timing provenance
            subtitle_prep = self._prepare_subtitles_with_evidence(clip, profile)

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
                subtitle_path=subtitle_prep.path,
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
                    success=False,
                    clip_id=clip_id,
                    duration_ms=render_duration,
                    error=result.get("error", "FFmpeg execution failed"),
                    ffmpeg_command=cmd,
                    caption_timing_source=subtitle_prep.timing_source,
                    caption_event_count=subtitle_prep.event_count,
                    caption_warnings=subtitle_prep.warnings,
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
                caption_timing_source=subtitle_prep.timing_source,
                caption_event_count=subtitle_prep.event_count,
                caption_warnings=subtitle_prep.warnings,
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
        return self._prepare_subtitles_with_evidence(clip, profile).path

    def _prepare_subtitles_with_evidence(
        self,
        clip: EditableClip,
        profile: ExportProfile,
    ) -> SubtitlePreparation:
        """Generate ASS subtitles and expose whether timing came from words."""
        if not clip.render_settings.subtitle_enabled:
            return SubtitlePreparation(timing_source="none")

        overrides = clip.subtitle_overrides
        if overrides is not None and overrides.caption_document and overrides.caption_style:
            # Editable caption document: the same layout rules as the preview.
            subtitle_dir = (
                cfg.RENDERED_DIR
                / (clip.video_id[:2] if len(clip.video_id) >= 2 else clip.video_id)
                / clip.video_id
                / "subtitles"
            )
            subtitle_dir.mkdir(parents=True, exist_ok=True)
            subtitle_path = subtitle_dir / f"{clip.clip_id}_{profile.name}.ass"
            subtitle_path.write_text(
                render_ass(overrides.caption_document, overrides.caption_style,
                           profile.width, profile.height, profile.name),
                encoding="utf-8",
            )
            return SubtitlePreparation(
                path=str(subtitle_path),
                timing_source="caption_document",
                event_count=len(overrides.caption_document.get("cues", [])),
                warnings=list(overrides.caption_warnings),
            )

        theme_name = clip.render_settings.subtitle_style
        theme = get_theme(theme_name)

        if clip.subtitle_overrides and clip.subtitle_overrides.style_name:
            override_theme = get_theme(clip.subtitle_overrides.style_name)
            if override_theme:
                theme = override_theme

        if theme is None:
            return SubtitlePreparation(
                timing_source="none",
                warnings=[
                    f"Subtitle theme {theme_name!r} is unavailable; no "
                    "subtitle file was generated."
                ],
            )

        style = theme.default_style.to_ass_style()

        text = clip.transcript_excerpt
        if clip.subtitle_overrides and clip.subtitle_overrides.text:
            text = clip.subtitle_overrides.text

        warnings: list[str] = []
        if clip.subtitle_overrides:
            warnings.extend(clip.subtitle_overrides.caption_warnings)

        events = (
            clip.subtitle_overrides.events
            if clip.subtitle_overrides is not None
            else []
        )
        timing_source = "text_estimate"
        if events:
            segments, event_warnings = _normalize_caption_events(
                events, clip.duration
            )
            warnings.extend(event_warnings)
            timing_source = "word_timestamps"
            if not segments:
                warnings.append(
                    "Word-timed caption events were invalid after clamping; "
                    "falling back to estimated text timing."
                )
                segments = _caption_chunks(text, clip.duration)
                timing_source = "text_estimate"
        else:
            segments = _caption_chunks(text, clip.duration)
            if (
                clip.subtitle_overrides is not None
                and clip.subtitle_overrides.caption_timing_source
                == "word_timestamps"
            ):
                warnings.append(
                    "Word-timed caption events were unavailable; falling back "
                    "to estimated text timing."
                )

        if not segments:
            return SubtitlePreparation(
                timing_source="none",
                warnings=warnings,
            )

        composer = make_ass_document(
            segments=segments,
            style=style,
            resolution_x=profile.width,
            resolution_y=profile.height,
            vertical_position_percent=profile.subtitle_style.vertical_position_percent,
        )

        # Apply vertical offset. ASS MarginV is measured from the bottom, so a
        # positive offset moves captions up. Always combine it with the style's
        # base margin and keep the result on screen; otherwise a negative
        # offset can push the caption entirely below the frame.
        if clip.subtitle_overrides:
            offset = clip.subtitle_overrides.vertical_offset
            if offset != 0:
                base_margin = style.margin_v
                for event in composer.events:
                    event.margin_v = max(
                        24,
                        min(
                            profile.height - 24,
                            base_margin + offset,
                        ),
                    )

        # Apply font size override
        if clip.subtitle_overrides and clip.subtitle_overrides.font_size_override:
            for s in composer.styles:
                s.font_size = clip.subtitle_overrides.font_size_override

        subtitle_dir = (
            cfg.RENDERED_DIR
            / (clip.video_id[:2] if len(clip.video_id) >= 2 else clip.video_id)
            / clip.video_id
            / "subtitles"
        )
        subtitle_dir.mkdir(parents=True, exist_ok=True)
        subtitle_path = subtitle_dir / f"{clip.clip_id}_{profile.name}.ass"
        composer.save(str(subtitle_path))

        return SubtitlePreparation(
            path=str(subtitle_path),
            timing_source=timing_source,
            event_count=len(segments),
            warnings=warnings,
        )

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
        layout = clip.render_settings.layout
        if layout == "auto" and not crop_params:
            layout, evidence = choose_layout(
                source_path, clip.start_time, clip.end_time,
                profile.width, profile.height, ffmpeg_bin=self._ffmpeg_bin,
            )
            default_storage_logger.info(
                "Layout chosen",
                extra={"clip_id": clip.clip_id, "layout": layout, **evidence},
            )
            if layout == FILL and cfg.FACE_FRAMING:
                crop_params, layout = self._face_framing(source_path, clip, profile, crop_params, layout)
            clip.render_settings.layout = layout  # recorded so the editor previews the same framing
        return RenderCommandBuilder.for_clip(
            source_path=source_path,
            output_path=output_path,
            start_time=clip.start_time,
            end_time=clip.end_time,
            profile=profile,
            subtitle_path=subtitle_path,
            crop_params=crop_params,
            ffmpeg_bin=self._ffmpeg_bin,
            layout=layout,
        ).build()

    def _face_framing(self, source_path, clip, profile, crop_params, layout):
        """Centre crop, face crop or blurred fit from the faces in the clip; never fails the render."""
        try:
            src_w, src_h = FaceDetector._get_source_dimensions(source_path)
            if not src_w or not src_h:
                return crop_params, layout
            decision = face_framing(source_path, clip.start_time, clip.end_time, src_w, src_h,
                                    profile.width, profile.height, ffmpeg_bin=self._ffmpeg_bin)
        except Exception as exc:  # face analysis is an optimisation: fall back to the centre crop
            default_storage_logger.warning("Face framing failed", extra={"clip_id": clip.clip_id, "error": str(exc)})
            return crop_params, layout
        if not decision:
            return crop_params, layout
        decision["source"] = [src_w, src_h]
        clip.render_settings.framing = decision
        default_storage_logger.info("Face framing", extra={"clip_id": clip.clip_id, "mode": decision["mode"],
                                                           "reason": decision["reason"]})
        if decision["mode"] == "face":
            return decision["crop"], layout
        if decision["mode"] == "fit_blur":
            return crop_params, FIT_BLUR
        return crop_params, layout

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


def _normalize_caption_events(
    events: list[Any],
    duration: float,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Clamp explicit caption events to the clip and prevent overlap."""
    normalized: list[dict[str, Any]] = []
    warnings: list[str] = []
    if duration <= 0:
        return normalized, ["Clip duration is invalid; caption events were dropped."]

    prepared: list[dict[str, Any]] = []
    for event in events:
        try:
            start = max(0.0, min(float(event.start), duration))
            end = max(0.0, min(float(event.end), duration))
        except (TypeError, ValueError, AttributeError):
            warnings.append("A caption event had invalid timing and was dropped.")
            continue
        text = " ".join(str(getattr(event, "text", "") or "").split())
        text = text.replace("{", "(").replace("}", ")")
        if not text:
            warnings.append("A caption event had no text and was dropped.")
            continue
        if end <= start:
            warnings.append(
                "A caption event ended before it started and was dropped."
            )
            continue
        prepared.append(
            {"start": round(start, 3), "end": round(end, 3), "text": text}
        )

    prepared.sort(key=lambda item: (item["start"], item["end"]))
    previous_end = 0.0
    for item in prepared:
        if item["start"] < previous_end:
            item["start"] = previous_end
            warnings.append(
                "A caption event start was clamped to the previous event end."
            )
        if item["end"] <= item["start"]:
            warnings.append(
                "A caption event was dropped after overlap clamping."
            )
            continue
        normalized.append(item)
        previous_end = item["end"]
    return normalized, warnings


def _caption_chunks(text: str, duration: float) -> list[dict[str, Any]]:
    """Split caption copy into readable, clip-relative subtitle events.

    Captions are timed from 0 because FFmpeg seeks before the source input.
    Absolute source timestamps would delay or hide the text.
    """
    clean = " ".join(str(text or "").split())
    if not clean or duration <= 0:
        return []

    words = clean.split()
    chunk_size = 7 if len(words) > 7 else max(1, len(words))
    chunks = [
        " ".join(words[index:index + chunk_size])
        for index in range(0, len(words), chunk_size)
    ]
    total_words = max(1, len(words))
    elapsed = 0.0
    segments: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        weight = len(chunk.split()) / total_words
        if index == len(chunks) - 1:
            end = duration
        else:
            end = min(duration, elapsed + max(0.8, duration * weight))
        if end <= elapsed:
            end = min(duration, elapsed + 0.5)
        if end <= elapsed:
            break
        segments.append(
            {
                "start": round(elapsed, 3),
                "end": round(end, 3),
                "text": chunk.replace("{", "(").replace("}", ")"),
            }
        )
        elapsed = end
    return segments


default_render_orchestrator = RenderOrchestrator()
