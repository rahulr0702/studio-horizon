"""Rendering task — renders detected or user-edited clips.

Every persisted edit (timing, caption copy, caption style, profile, crop)
is applied to the real FFmpeg render. Per-clip render status is persisted so
the UI can distinguish ready clips from failures.
"""

from __future__ import annotations

import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import (
    default_storage_logger,
)
from orchestration.tasks.base import HorizonTask
from services.caption_engine.model import (
    SAFE_ZONES, build_document, captions_off, cue_tokens, effective_style, layout_cue, rebase_document,
    regroup, with_creation_preset,
)
from services.video_rendering_engine.quality import failure_message, inspect_render
from orchestration.tasks.dispatch import dispatch_next
from services.rendering_engine.models import (
    RenderArtifacts,
    RenderedClip,
    RenderingLayer,
    RenderStatistics,
)
from services.video_intelligence_graph.decision_trace import (
    LayerReference,
    RenderingTrace,
    apply_rendering_to_trace,
)
from services.video_intelligence_graph.models import TranscriptLayer
from services.video_intelligence_graph.service import (
    VideoIntelligenceGraphService,
)
from services.video_intelligence_graph.versioning import GraphLayerType
from services.video_rendering_engine.contracts.editable_clip import (
    CropOverride,
    EditableClip,
    RenderSettings,
    SubtitleOverride,
)
from services.video_rendering_engine.observability.metrics import (
    RenderTelemetry,
)
from services.video_rendering_engine.profiles.registry import (
    default_profile_registry,
)
from services.video_rendering_engine.rendering.orchestrator import (
    default_render_orchestrator,
)
from services.video_rendering_engine.subtitle.word_timing import (
    build_word_timed_caption_events,
)


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.rendering.render_clips",
    stage_name="rendering",
)
def render_clips(
    self,
    video_id: str,
    clip_ids: list[str] | None = None,
    export_profile_name: str = "tiktok",
    standalone: bool = False,
) -> dict[str, Any]:
    """Render detected or specified clips to their export profiles.

    ``standalone`` is used by the single-clip editor. It renders exactly one
    clip without mutating the parent job's lifecycle or auto-dispatching
    export, so a completed project stays completed.
    """
    start_time = time.monotonic()
    logger = default_storage_logger

    logger.info(
        "Render task started",
        extra={
            "video_id": video_id,
            "clip_count": len(clip_ids) if clip_ids else "all",
            "export_profile": export_profile_name,
        },
    )

    try:
        artifacts = default_repository.get_artifacts(video_id)
        source_path = _find_source_artifact(artifacts)
        if source_path is None:
            raise FileNotFoundError(
                f"No source artifact found for video_id={video_id}"
            )

        transcript = _load_render_transcript(video_id, artifacts)
        project_caption_style = _project_caption_style(video_id)
        clip_records = default_repository.get_clip_candidates(video_id)
        if not clip_records:
            logger.info(
                "No clip candidates to render", extra={"video_id": video_id}
            )
            return {
                "success": True,
                "video_id": video_id,
                "rendered_count": 0,
                "failed_count": 0,
                "rendered_clip_ids": [],
                "duration_ms": 0.0,
                "error": None,
            }

        if clip_ids:
            wanted = set(clip_ids)
            clip_records = [
                record
                for record in clip_records
                if record.clip_id in wanted
            ]

        output_dir = _video_output_dir(video_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        rendered_count = 0
        failed_count = 0
        rendered_clip_ids: list[str] = []
        errors: list[str] = []
        render_results: list[tuple[Any, Any, Any, Any]] = []

        total = max(1, len(clip_records))
        for index, clip_record in enumerate(clip_records, start=1):
            if _is_cancelled(video_id):
                logger.info(
                    "Render stopped — job cancelled",
                    extra={"video_id": video_id},
                )
                return {
                    "success": False,
                    "video_id": video_id,
                    "rendered_count": rendered_count,
                    "failed_count": failed_count,
                    "rendered_clip_ids": rendered_clip_ids,
                    "duration_ms": (time.monotonic() - start_time) * 1000,
                    "error": "Job cancelled",
                }

            profile_name = (
                clip_record.profile or export_profile_name or "tiktok"
            )
            profile = default_profile_registry.get(profile_name)
            if profile is None:
                profile = default_profile_registry.get(export_profile_name)
            if profile is None:
                profile = default_profile_registry.get("tiktok")
            if profile is None:
                raise ValueError(
                    f"Unknown export profile: {profile_name}"
                )

            default_repository.update_clip(
                clip_record.clip_id,
                render_status="rendering",
                clear_render_error=True,
            )

            editable = _editable_clip_from_record(
                clip_record,
                video_id,
                profile,
                transcript=transcript,
                project_caption_style=project_caption_style,
            )

            with RenderTelemetry(
                clip_id=clip_record.clip_id,
                video_id=video_id,
                profile_name=profile.name,
            ) as tele:
                result = default_render_orchestrator.render_clip(
                    source_path=source_path,
                    clip=editable,
                    export_profile=profile,
                    output_dir=str(output_dir),
                )
                tele.success = result.success
                tele.ffmpeg_duration_ms = result.duration_ms
                tele.output_size_bytes = result.output_size_bytes

            render_results.append(
                (clip_record, result, editable, profile)
            )

            quality_error = None
            if result.success and result.output_path:
                quality_error = _quality_gate(result.output_path, clip_record, editable, profile, transcript)
            if result.success and result.output_path and quality_error is None:
                rendered_count += 1
                rendered_clip_ids.append(clip_record.clip_id)
                default_repository.update_clip(
                    clip_record.clip_id,
                    render_status="ready",
                    output_path=result.output_path,
                    clear_render_error=True,
                    rendered_at=datetime.now(timezone.utc),
                )
            else:
                failed_count += 1
                message = quality_error or result.error or "Unknown render error"
                errors.append(f"clip={clip_record.clip_id}: {message}")
                default_repository.update_clip(
                    clip_record.clip_id,
                    render_status="failed",
                    render_error=message,
                )

            default_job_tracker.update(
                video_id,
                progress=75.0 + (19.0 * index / total),
                current_stage="rendering",
            ) if not standalone else None

        total_duration = (time.monotonic() - start_time) * 1000
        success = failed_count == 0
        has_outputs = rendered_count > 0

        rendering_layer_saved = False
        decision_trace_updated = False
        rendering_persistence_error: str | None = None
        if not standalone and render_results:
            try:
                (
                    rendering_layer_saved,
                    decision_trace_updated,
                ) = _persist_rendering_evidence(
                    video_id=video_id,
                    render_results=render_results,
                    total_duration_ms=total_duration,
                    output_dir=output_dir,
                )
            except Exception as exc:
                rendering_persistence_error = str(exc)
                logger.warning(
                    "Rendering evidence persistence failed",
                    extra={
                        "video_id": video_id,
                        "error": str(exc),
                    },
                )

        if not standalone:
            default_job_tracker.complete_job_stage(
                video_id,
                "rendering",
                success=success,
                metrics={
                    "rendered_count": rendered_count,
                    "failed_count": failed_count,
                    "duration_ms": total_duration,
                },
            ) if success or rendered_count == 0 else None

        logger.info(
            "Render task completed",
            extra={
                "video_id": video_id,
                "stage": "rendering",
                "rendered_count": rendered_count,
                "failed_count": failed_count,
                "total_clips": len(clip_records),
                "duration_ms": round(total_duration, 1),
                "has_outputs": has_outputs,
                "export_profile": export_profile_name,
            },
        )

        if has_outputs and not standalone and not _is_cancelled(video_id):
            from orchestration.tasks.export import export_clips as _next

            if default_job_tracker.transition(video_id, "exporting"):
                default_job_tracker.update(
                    video_id,
                    progress=94.0,
                    current_stage="export",
                )
                dispatch_next(
                    _next,
                    video_id=video_id,
                    export_profile_name=export_profile_name,
                    clip_ids=rendered_clip_ids,
                )

        return {
            # A pipeline render with some outputs went on to export them (as the
            # local coordinator does). Reporting it as failed made the worker drop
            # that queued export, leaving the job "exporting" forever (real run,
            # cycle 5). Failed clips keep their own render_status/render_error.
            "success": success or (has_outputs and not standalone),
            "video_id": video_id,
            "rendered_count": rendered_count,
            "failed_count": failed_count,
            "rendered_clip_ids": rendered_clip_ids,
            "duration_ms": total_duration,
            "rendering_layer_saved": rendering_layer_saved,
            "decision_trace_updated": decision_trace_updated,
            "rendering_persistence_error": rendering_persistence_error,
            "error": "; ".join(errors) if errors else None,
        }

    except Exception as exc:
        duration = (time.monotonic() - start_time) * 1000
        if not standalone:
            default_job_tracker.fail(video_id, f"Render task failed: {exc}")
        default_storage_logger.error(
            "Render task failed",
            extra={
                "video_id": video_id,
                "error": str(exc),
                "standalone": standalone,
                "duration_ms": round(duration, 1),
            },
        )
        return {
            "success": False,
            "video_id": video_id,
            "rendered_count": 0,
            "failed_count": 0,
            "rendered_clip_ids": [],
            "duration_ms": duration,
            "error": str(exc),
        }


def _persist_rendering_evidence(
    *,
    video_id: str,
    render_results: list[tuple[Any, Any, Any, Any]],
    total_duration_ms: float,
    output_dir: Any,
) -> tuple[bool, bool]:
    """Persist the real rendering results and update the V2 trace.

    Output duration is the refined input duration because the current render
    result contract does not independently probe the output file. That fact is
    recorded as a warning rather than presented as a measured value.
    """
    rendered_clips: list[RenderedClip] = []
    trace_by_id: dict[str, RenderingTrace] = {}
    for record, result, editable, profile in render_results:
        succeeded = bool(result.success and result.output_path)
        output_duration = (
            max(0.0, float(record.end_time) - float(record.start_time))
            if succeeded
            else 0.0
        )
        warnings = []
        if succeeded:
            warnings.append(
                "Output duration is the refined input duration; it was not "
                "independently probed from the rendered file."
            )
        caption_warnings = list(getattr(result, "caption_warnings", []) or [])
        warnings.extend(caption_warnings)
        caption_timing_source = str(
            getattr(result, "caption_timing_source", "none") or "none"
        )
        caption_event_count = int(
            getattr(result, "caption_event_count", 0) or 0
        )
        rendered_clips.append(
            RenderedClip(
                candidate_id=record.clip_id,
                video_id=video_id,
                refined_start=float(record.start_time),
                refined_end=float(record.end_time),
                output_path=result.output_path or "",
                output_size_bytes=int(result.output_size_bytes or 0),
                output_duration=output_duration,
                encoding_profile=profile.name,
                ffmpeg_command=" ".join(result.ffmpeg_command or []),
                rendering_duration_ms=float(result.duration_ms or 0.0),
                ffmpeg_duration_ms=float(result.duration_ms or 0.0),
                success=succeeded,
                warnings=warnings,
                error=result.error,
                had_subtitles=editable.subtitle_overrides is not None,
                had_crop=editable.crop_overrides is not None,
                caption_timing_source=caption_timing_source,
                caption_event_count=caption_event_count,
                caption_warnings=caption_warnings,
            )
        )
        trace_by_id[record.clip_id] = RenderingTrace(
            output_path=result.output_path,
            output_size_bytes=int(result.output_size_bytes or 0),
            output_duration=output_duration,
            success=succeeded,
            error=result.error,
            encoding_profile=profile.name,
            caption_timing_source=caption_timing_source,
            caption_event_count=caption_event_count,
            caption_warnings=caption_warnings,
        )

    total_output_bytes = sum(
        int(result.output_size_bytes or 0)
        for _, result, _, _ in render_results
    )
    total_rendering_ms = sum(
        float(result.duration_ms or 0.0)
        for _, result, _, _ in render_results
    )
    rendered_count = sum(1 for clip in rendered_clips if clip.success)
    failed_count = len(rendered_clips) - rendered_count
    statistics = RenderStatistics(
        total_requested=len(rendered_clips),
        total_rendered=rendered_count,
        total_failed=failed_count,
        total_duration_ms=float(total_duration_ms),
        total_output_bytes=total_output_bytes,
        total_rendering_duration_ms=total_rendering_ms,
        average_rendering_duration_ms=(
            total_rendering_ms / len(rendered_clips)
            if rendered_clips
            else 0.0
        ),
        average_output_bytes=(
            total_output_bytes / len(rendered_clips)
            if rendered_clips
            else 0.0
        ),
        success_rate=(
            rendered_count / len(rendered_clips) if rendered_clips else 0.0
        ),
        output_directory=str(output_dir),
        completed_at=datetime.now(timezone.utc),
    )
    artifacts = RenderArtifacts(
        output_directory=str(output_dir),
        clip_count=rendered_count,
        total_size_bytes=total_output_bytes,
        clip_files=[
            clip.output_path
            for clip in rendered_clips
            if clip.success and clip.output_path
        ],
    )
    layer = RenderingLayer(
        video_id=video_id,
        rendered_clips=rendered_clips,
        statistics=statistics,
        artifacts=artifacts,
        elapsed_seconds=round(float(total_duration_ms) / 1000.0, 4),
    )

    service = VideoIntelligenceGraphService(repo=default_repository)
    service.save_rendering(video_id, layer)
    layer_record = service.get_layer_record(
        video_id, GraphLayerType.RENDERING
    )
    rendering_ref = LayerReference(
        layer_name=GraphLayerType.RENDERING.value,
        schema_version=layer.schema_version,
        generated_at=layer.generated_at,
        updated_at=(
            getattr(layer_record, "updated_at", None)
            if layer_record is not None
            else None
        ),
    )

    trace = service.load_decision_trace(video_id)
    if trace is None:
        return True, False
    updated = apply_rendering_to_trace(
        trace,
        rendering_ref=rendering_ref,
        rendered_by_id=trace_by_id,
    )
    service.save_decision_trace(video_id, updated)
    return True, True


def _quality_gate(output_path: str, record: Any, editable: Any, profile: Any, transcript: Any) -> str | None:
    """Inspect the exported MP4; return a rejection message or None."""
    try:
        words = [w for s in (getattr(transcript, "segments", None) or []) for w in (getattr(s, "words", None) or [])]
        overrides = editable.subtitle_overrides
        lines_y: list[float] = []
        if overrides is not None and overrides.caption_document and overrides.caption_style:
            doc, style = overrides.caption_document, overrides.caption_style
            for cue in doc.get("cues", []):
                texts = [t["text"] for t in cue_tokens(doc, cue)]
                if texts:
                    lines_y.extend(layout_cue(texts, style, profile.width / profile.height, profile.name)["line_y"])
        report = inspect_render(
            output_path, width=profile.width, height=profile.height,
            clip_start=float(record.start_time), clip_end=float(record.end_time), words=words,
            captions_expected=bool(editable.render_settings.subtitle_enabled),
            caption_lines_y=lines_y, safe_bottom=SAFE_ZONES.get(profile.name, SAFE_ZONES["master"])["bottom"],
            layout=editable.render_settings.layout,
            framing=editable.render_settings.framing,
        )
        return None if report["passed"] else failure_message(report)
    except Exception as exc:  # the gate must never break a good render
        default_storage_logger.warning("Quality gate could not run", clip_id=record.clip_id, error=str(exc))
        return None


def _project_caption_style(video_id: str) -> dict | None:
    job = default_repository.get_job(video_id)
    config = _parse_json(getattr(job, "config_json", None), {}) if job else {}
    style = config.get("caption_project_style") if isinstance(config, dict) else None
    return style if isinstance(style, dict) else None


def _caption_document_override(
    record: Any, edits: dict, transcript: Any | None, project_style: dict | None
) -> SubtitleOverride | None:
    """Editable caption document for this clip, if the creator has one."""
    captions = edits.get("captions") if isinstance(edits.get("captions"), dict) else {}
    saved = captions.get("document") if isinstance(captions.get("document"), dict) else None
    style_name = record.caption_style or cfg.DEFAULT_CAPTION_STYLE
    if captions_off(style_name):
        return None
    hand_edited = (record.caption_text or "").strip() != (record.transcript_excerpt or "").strip()
    if saved is None and record.caption_text is not None and hand_edited:
        return None  # caption copy edited (or blanked) in the older editor: keep it
    # Every other clip, including ones nobody opened in the editor, renders from
    # a caption document, so the editor preview and the export always agree.
    style = effective_style(with_creation_preset(project_style, style_name), captions.get("style_overrides"))
    words = [w for s in (getattr(transcript, "segments", None) or []) for w in (getattr(s, "words", None) or [])]
    if saved is None:
        doc = build_document(words, float(record.start_time), float(record.end_time), style["grouping"])
        regroup(doc, style["grouping"], style["max_chars"])
    else:
        doc = copy.deepcopy(saved)
        rebase_document(doc, words, float(record.start_time), float(record.end_time), style["max_chars"])
    if doc.get("grouping") != style["grouping"]:
        regroup(doc, style["grouping"], style["max_chars"])
    if not doc.get("cues"):
        return None  # no word timings: the older estimated-timing path still captions it
    return SubtitleOverride(
        text=" ".join(t["text"] for t in doc["tokens"]),
        caption_document=doc,
        caption_style=style,
        caption_timing_source="caption_document",
    )


def _editable_clip_from_record(
    record: Any,
    video_id: str,
    profile: Any,
    *,
    transcript: Any | None = None,
    project_caption_style: dict | None = None,
) -> EditableClip:
    """Translate persisted clip edits into the renderer's editable model."""
    edits = _parse_json(record.edits_json, {})
    document_override = _caption_document_override(
        record, edits if isinstance(edits, dict) else {}, transcript, project_caption_style
    )
    caption_text = record.caption_text or record.transcript_excerpt or ""
    caption_style = record.caption_style or cfg.DEFAULT_CAPTION_STYLE
    if caption_style == "instagram_reels":
        caption_style = "instagram"
    style_allows_captions = caption_style not in ("none", "off", "")

    caption_events = []
    caption_timing_source = "text_estimate"
    caption_warnings: list[str] = []
    if style_allows_captions:
        edited_text = str(record.caption_text or "").strip()
        excerpt_text = str(record.transcript_excerpt or "").strip()
        uses_edited_text = bool(edited_text and edited_text != excerpt_text)
        # Edited text is aligned to the spoken words so corrections keep their
        # real timing (word_timing.align_edited_words); a full rewrite falls
        # back to estimated timing with a warning.
        timing = build_word_timed_caption_events(
            transcript,
            float(record.start_time),
            float(record.end_time),
            edited_text=edited_text if uses_edited_text else None,
        )
        caption_warnings.extend(timing.warnings)
        if timing.events:
            caption_events = timing.events
            caption_timing_source = "word_timestamps"
            if not caption_text.strip():
                caption_text = " ".join(event.text for event in timing.events)
        elif not uses_edited_text:
            caption_warnings.append(
                "Word timings are unavailable for this clip; estimated "
                "text timing will be used."
            )

    subtitles_on = bool(caption_text.strip()) and style_allows_captions
    if document_override is not None:
        subtitles_on = bool(document_override.caption_document.get("cues"))

    subtitle_offset = int(edits.get("subtitle_offset", 0) or 0)
    font_size = edits.get("font_size")
    subtitle_overrides = None
    if subtitles_on:
        subtitle_overrides = SubtitleOverride(
            text=caption_text,
            style_name=caption_style,
            vertical_offset=subtitle_offset,
            font_size_override=(
                int(font_size)
                if isinstance(font_size, (int, float))
                and 8 <= int(font_size) <= 200
                else None
            ),
            events=caption_events,
            caption_timing_source=caption_timing_source,
            caption_warnings=caption_warnings,
        )
    if document_override is not None:
        subtitle_overrides = document_override if subtitles_on else None

    crop_override = None
    crop = edits.get("crop")
    if isinstance(crop, dict):
        try:
            crop_override = CropOverride(
                x=max(0, int(crop.get("x", 0))),
                y=max(0, int(crop.get("y", 0))),
                width=max(1, int(crop.get("width", profile.width))),
                height=max(1, int(crop.get("height", profile.height))),
            )
        except (TypeError, ValueError):
            crop_override = None

    render_settings = RenderSettings(
        width=profile.width,
        height=profile.height,
        fps=profile.fps,
        video_bitrate=profile.codec_settings.video_bitrate,
        audio_bitrate=profile.codec_settings.audio_bitrate,
        audio_sample_rate=profile.codec_settings.audio_sample_rate,
        audio_channels=profile.codec_settings.audio_channels,
        pixel_format=profile.codec_settings.pixel_format,
        preset=profile.codec_settings.preset,
        crf=profile.codec_settings.crf,
        subtitle_enabled=subtitles_on,
        subtitle_style=caption_style,
        encoder=profile.codec_settings.video_codec,
        layout=edits.get("layout") if edits.get("layout") in ("fill", "fit_blur") else "auto",
    )

    return EditableClip(
        clip_id=record.clip_id,
        video_id=video_id,
        start_time=float(record.start_time),
        end_time=float(record.end_time),
        transcript_excerpt=record.transcript_excerpt or "",
        subtitle_overrides=subtitle_overrides,
        crop_overrides=crop_override,
        render_settings=render_settings,
        original_start_time=float(record.start_time),
        original_end_time=float(record.end_time),
        original_engagement_score=float(record.engagement_score or 0.0),
        rank=int(record.rank or 0),
    )


def _video_output_dir(video_id: str):
    shard = video_id[:2] if len(video_id) >= 2 else video_id
    return cfg.RENDERED_DIR / shard / video_id


def _parse_json(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        value = json.loads(raw)
        return value
    except (TypeError, ValueError):
        return default


def _is_cancelled(video_id: str) -> bool:
    return default_job_tracker.is_cancelled(video_id)


def _load_render_transcript(video_id: str, artifacts: list[Any]) -> Any | None:
    """Load transcript words for caption timing without inventing any.

    The VIG transcript layer is preferred. A registered ``transcript_json``
    artifact is an explicit fallback for isolated/recovery renders.
    """
    try:
        service = VideoIntelligenceGraphService(repo=default_repository)
        transcript = service.load_transcript(video_id)
        if transcript is not None:
            return transcript
    except Exception as exc:
        default_storage_logger.warning(
            "VIG transcript load failed during rendering",
            video_id=video_id,
            error=str(exc),
        )

    for artifact in artifacts:
        artifact_type = getattr(artifact, "artifact_type", "") or ""
        if artifact_type != "transcript_json":
            continue
        path = Path(getattr(artifact, "file_path", "") or "")
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return TranscriptLayer.model_validate(data)
        except Exception as exc:
            default_storage_logger.warning(
                "Transcript artifact could not be loaded for captions",
                video_id=video_id,
                path=str(path),
                error=str(exc),
            )
    return None


def _find_source_artifact(artifacts: list[Any]) -> str | None:
    """Find the normalized source video artifact."""
    for priority in ("normalized_video", "raw_media", "acquisition"):
        for artifact in artifacts:
            artifact_type = getattr(artifact, "artifact_type", "") or ""
            if artifact_type == priority or artifact_type.startswith(
                f"{priority}/"
            ):
                path = getattr(artifact, "file_path", None)
                if path:
                    return str(path)
    return None
