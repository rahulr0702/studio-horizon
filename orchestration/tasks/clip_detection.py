"""Clip detection task.

Detects high-engagement moments from a transcript, persists the editable
clip records, and dispatches rendering. When a video contains no speech,
ReelIQ falls back to transparent time-window clips rather than failing the
whole job.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from orchestration.v2_production import (
    ProductionSelectionPolicy,
    V2PersistenceError,
    V2SelectionError,
    persist_decision_trace,
    run_v2_selection,
)
from services.clip_detection_engine.segmentation.content_units import content_words, repeated_share
from services.clip_detection_engine.contracts.clip_contracts import (
    ClipCandidate,
    RankedClipCollection,
    RankingMetadata,
    make_clip_id,
)
from services.clip_detection_engine.entrypoint import detect_clips
from services.clip_detection_engine.evidence import (
    MediaEvidence,
    align_windows_to_shots,
    apply_evidence,
)
from services.video_intelligence_graph.service import (
    VideoIntelligenceGraphService,
)

from .base import HorizonTask
from .dispatch import dispatch_next

_DIRECTION_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "i", "in", "into", "is", "it", "its", "me", "my", "of",
    "on", "or", "our", "so", "that", "the", "their", "this", "to", "was",
    "we", "with", "you", "your", "make", "find", "clip", "clips", "moment",
    "moments", "video", "best", "most", "about", "any", "all", "should",
}


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.clip_detection.detect",
    stage_name="clip_detection",
)
def detect_clips_task(
    self,
    video_id: str,
    transcript_path: str,
) -> dict[str, Any]:
    """Detect clip candidates, persist them, and dispatch rendering."""
    start = time.monotonic()

    try:
        job = default_repository.get_job(video_id)
        job_config = _job_config(job)
        media = _reconstruct_media(video_id)
        transcript = _load_transcript(transcript_path)

        if transcript is None:
            raise RuntimeError(f"Cannot load transcript from {transcript_path}")

        default_job_tracker.update(
            video_id,
            progress=64.0,
            current_stage="clip_detection",
        )

        used_fallback = not bool(getattr(transcript, "segments", None))
        requested_clips = _requested_clip_count(job_config)
        direction = str(job_config.get("direction") or "").strip()
        source_duration = _source_duration(job, transcript)
        v2_enabled = _v2_enabled(job_config)
        v2_fallback_enabled = _v2_fallback_enabled(job_config)
        service = VideoIntelligenceGraphService(repo=default_repository)

        v2_result = None
        v2_failure: V2SelectionError | None = None
        v2_status = "disabled"
        selection_source = "legacy"
        selection_warnings: list[str] = []
        stale_layers_cleared = 0

        # A re-run replaces the production clip set. Remove the previous V2
        # decision chain so persisted layers cannot describe clips that no
        # longer exist. This is scoped to V2 layers only.
        try:
            stale_layers_cleared = (
                service.clear_production_decision_layers(video_id)
            )
        except Exception as exc:
            message = f"Could not clear stale V2 decision layers: {exc}"
            selection_warnings.append(message)
            if v2_enabled:
                v2_failure = V2PersistenceError(
                    "stale_layer_cleanup_failed",
                    message,
                    stage="persistence",
                )
                v2_status = "failed"

        if v2_enabled and v2_failure is not None and not v2_fallback_enabled:
            raise RuntimeError(
                f"V2 selection cannot start: {v2_failure}"
            ) from v2_failure

        def _legacy_fallback(reason: V2SelectionError) -> list[ClipCandidate]:
            """Select with the real legacy detector and record why."""
            nonlocal v2_failure, v2_status, selection_source
            v2_failure = reason
            v2_status = "fallback"
            selection_source = "legacy_fallback"
            selection_warnings.append(
                f"V2 selection failed ({reason.code} at {reason.stage}): "
                f"{reason}; the legacy detector was used."
            )
            default_storage_logger.warning(
                "V2 selection failed; using legacy detector",
                extra={
                    "video_id": video_id,
                    "v2_failure_code": reason.code,
                    "v2_failure_stage": reason.stage,
                    "v2_failure_message": str(reason),
                },
            )
            try:
                service.clear_production_decision_layers(video_id)
            except Exception as cleanup_exc:
                selection_warnings.append(
                    "Could not clear partial V2 layers after fallback: "
                    f"{cleanup_exc}"
                )
            collection = _legacy_collection(
                video_id, media, transcript, used_fallback
            )
            return list(collection.clips)

        if used_fallback:
            collection = _fallback_collection(
                video_id,
                source_duration or 0.0,
                _audio_classification(transcript),
            )
            base_clips = list(collection.clips)
            if v2_enabled:
                v2_status = "skipped_no_speech"
                selection_warnings.append(
                    "V2 selection was skipped because the transcript has no "
                    "speech segments; transparent time-window clips were used."
                )
        elif v2_enabled and v2_failure is None:
            try:
                brain = service.load_all(video_id)
                policy = ProductionSelectionPolicy.from_job_config(
                    job_config,
                    cfg,
                    source_duration=source_duration,
                )
                v2_result = run_v2_selection(
                    brain,
                    policy,
                    service,
                    video_id=video_id,
                )
                if not v2_result.success:
                    raise v2_result.failure or V2SelectionError(
                        "unknown_v2_failure",
                        "V2 selection failed without a structured error.",
                    )
                selection_source = "v2"
                v2_status = "success"
                selection_warnings.extend(v2_result.warnings)
                base_clips = list(v2_result.clips)
            except V2SelectionError as exc:
                if not v2_fallback_enabled:
                    raise RuntimeError(
                        f"V2 selection failed ({exc.code}): {exc}; "
                        "legacy fallback is disabled."
                    ) from exc
                v2_result = None
                base_clips = _legacy_fallback(exc)
            except Exception as exc:
                failure = V2SelectionError(
                    "unexpected_error",
                    f"{type(exc).__name__}: {exc}",
                    stage="unknown",
                )
                if not v2_fallback_enabled:
                    raise RuntimeError(
                        f"V2 selection raised an unexpected error: {exc}; "
                        "legacy fallback is disabled."
                    ) from exc
                v2_result = None
                base_clips = _legacy_fallback(failure)
        else:
            if v2_enabled and v2_failure is not None:
                base_clips = _legacy_fallback(v2_failure)
            else:
                collection = _legacy_collection(
                    video_id, media, transcript, used_fallback
                )
                base_clips = list(collection.clips)

        if selection_source != "v2":
            base_clips = _with_media_evidence(
                video_id, base_clips, transcript, service, used_fallback,
                selection_warnings,
            )

        clips, available_clips, clip_count_note = _prepare_production_clips(
            base_clips,
            requested_clips=requested_clips,
            direction=direction,
            used_fallback=used_fallback,
            selection_source=selection_source,
            v2_failure=v2_failure,
        )
        if selection_source == "v2" and direction:
            selection_warnings.append(
                "The direction keyword boost was applied to V2 production "
                "scores after selection; it did not change which candidates "
                "V2 selected."
            )

        if not clips:
            raise RuntimeError(
                "No clips could be generated from this video. "
                "The source may be too short or contain no usable segments."
            )

        for index, clip in enumerate(clips, start=1):
            clip.rank = index

        existing_records = default_repository.get_clip_candidates(video_id)
        previous_ids = {record.clip_id for record in existing_records}
        clip_dicts = _build_clip_dicts(
            clips, job_config, existing_records
        )

        trace_saved = False
        try:
            saved = default_repository.replace_clip_candidates(
                video_id=video_id,
                clips=clip_dicts,
            )
            if v2_result is not None:
                records = default_repository.get_clip_candidates(video_id)
                persist_decision_trace(
                    video_id, v2_result, records, service
                )
                trace_saved = True
        except Exception as exc:
            if v2_result is None or not v2_fallback_enabled:
                raise
            failure = (
                exc
                if isinstance(exc, V2SelectionError)
                else V2PersistenceError(
                    "production_persistence_failed",
                    f"{type(exc).__name__}: {exc}",
                    stage="persistence",
                )
            )
            v2_result = None
            base_clips = _legacy_fallback(failure)
            clips, available_clips, clip_count_note = (
                _prepare_production_clips(
                    base_clips,
                    requested_clips=requested_clips,
                    direction=direction,
                    used_fallback=used_fallback,
                    selection_source=selection_source,
                    v2_failure=v2_failure,
                )
            )
            for index, clip in enumerate(clips, start=1):
                clip.rank = index
            existing_records = default_repository.get_clip_candidates(
                video_id
            )
            clip_dicts = _build_clip_dicts(
                clips, job_config, existing_records
            )
            saved = default_repository.replace_clip_candidates(
                video_id=video_id,
                clips=clip_dicts,
            )

        job_config["clip_count_requested"] = requested_clips
        job_config["clip_count_available"] = len(clips)
        job_config["selection_source"] = selection_source
        job_config["v2_status"] = v2_status
        job_config["v2_candidate_count"] = (
            v2_result.candidate_count if v2_result is not None else 0
        )
        job_config["v2_selected_count"] = (
            v2_result.selected_count if v2_result is not None else 0
        )
        job_config["v2_trace_saved"] = trace_saved
        job_config["v2_persisted_layers"] = (
            list(v2_result.persisted_layers)
            if v2_result is not None
            else []
        )
        job_config["v2_warnings"] = selection_warnings[:20]
        job_config["v2_stale_layers_cleared"] = stale_layers_cleared
        if v2_failure is not None:
            job_config["v2_failure"] = v2_failure.to_dict()
        else:
            job_config.pop("v2_failure", None)
        if clip_count_note:
            job_config["clip_count_note"] = clip_count_note
        else:
            job_config.pop("clip_count_note", None)
        default_job_tracker.update(video_id, config=job_config)

        profile = str(
            job_config.get("profile") or cfg.DEFAULT_EXPORT_PROFILE
        )

        duration_ms = (time.monotonic() - start) * 1000
        top_score = clips[0].engagement_score if clips else 0.0

        default_job_tracker.update(
            video_id,
            progress=75.0,
            current_stage="clip_detection",
        )
        default_storage_logger.info(
            "Clip detection complete — dispatching rendering",
            extra={
                "video_id": video_id,
                "clip_count": len(clips),
                "candidates_saved": saved,
                "previous_clip_ids": len(previous_ids),
                "top_score": top_score,
                "duration_ms": round(duration_ms, 1),
                "next_stage": "rendering",
                "direction_applied": bool(direction),
                "selection_source": selection_source,
                "v2_status": v2_status,
                "v2_failure_code": (
                    v2_failure.code if v2_failure is not None else None
                ),
                "v2_trace_saved": trace_saved,
            },
        )

        from orchestration.tasks.rendering import render_clips as _next

        default_job_tracker.transition(video_id, "rendering")
        dispatch_next(
            _next,
            video_id=video_id,
            clip_ids=[clip.clip_id for clip in clips],
            export_profile_name=profile,
        )

        return {
            "success": True,
            "video_id": video_id,
            "clip_count": len(clips),
            "requested_clip_count": requested_clips,
            "clip_count_note": clip_count_note,
            "candidates_saved": saved,
            "top_score": top_score,
            "duration_ms": duration_ms,
            "selection_source": selection_source,
            "v2_status": v2_status,
            "v2_failure": (
                v2_failure.to_dict() if v2_failure is not None else None
            ),
            "v2_warnings": selection_warnings,
            "v2_persisted_layers": (
                list(v2_result.persisted_layers)
                if v2_result is not None
                else []
            ),
            "v2_trace_saved": trace_saved,
            "v2_candidate_count": (
                v2_result.candidate_count if v2_result is not None else 0
            ),
            "v2_selected_count": (
                v2_result.selected_count if v2_result is not None else 0
            ),
            "error": None,
        }

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Clip detection failed: {exc}")
        return {
            "success": False,
            "video_id": video_id,
            "clip_count": 0,
            "candidates_saved": 0,
            "top_score": 0.0,
            "duration_ms": duration_ms,
            "error": str(exc),
        }


def _job_config(job: Any) -> dict[str, Any]:
    raw = getattr(job, "config_json", None)
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (TypeError, ValueError):
        return {}


def _apply_direction(
    clips: list[ClipCandidate], direction: str
) -> list[ClipCandidate]:
    """Apply an honest, deterministic keyword relevance boost.

    This is not an LLM. It boosts candidates whose transcript contains the
    creator's focus words and labels why. When no words match, scores are
    left untouched so the product never pretends direction was understood.
    """
    keywords = [
        token
        for token in re.findall(r"[a-z0-9']+", direction.lower())
        if len(token) > 2 and token not in _DIRECTION_STOPWORDS
    ]
    if not keywords:
        return clips

    unique_keywords = list(dict.fromkeys(keywords))[:8]
    for clip in clips:
        excerpt = (clip.transcript_excerpt or "").lower()
        matches = [word for word in unique_keywords if word in excerpt]
        if not matches:
            continue
        boost = min(0.25, 0.06 * len(matches))
        clip.engagement_score = round(
            min(1.0, clip.engagement_score + boost), 4
        )
        clip.reasons = list(clip.reasons) + [
            "Matches your direction: " + ", ".join(matches[:4])
        ]
    return clips


# What a no-transcript video most likely holds, from transcription evidence.
_AUDIO_LABELS = {
    "instrumental_music": "instrumental music with no vocals or speech",
    "no_speech": "no speech or vocals",
}


def _audio_classification(transcript: Any) -> str:
    detection = getattr(transcript, "speech_detection", None) or {}
    return str(detection.get("classification") or "no_speech")


def _fallback_collection(
    video_id: str, duration_seconds: float, classification: str = "no_speech"
) -> RankedClipCollection:
    """Create transparent fallback clips for video without speech.

    The excerpt stays empty so no placeholder text is burned in as a caption.
    """
    heard = _AUDIO_LABELS.get(classification, "no usable speech")
    duration = float(duration_seconds or 0.0)
    if duration <= 0:
        # Acquisition should always provide a duration, but keep the fallback
        # bounded rather than inventing a long video.
        duration = 30.0

    window = min(30.0, max(5.0, duration))
    if duration <= window:
        windows = [(0.0, duration)]
    else:
        windows = []
        start = 0.0
        while start + 1.0 < duration and len(windows) < cfg.MAX_CLIP_COUNT:
            end = min(duration, start + window)
            if end - start >= 2.0:
                windows.append((round(start, 3), round(end, 3)))
            start = end

    clips = []
    total = max(1, len(windows))
    for index, (start, end) in enumerate(windows):
        score = round(max(0.05, 0.18 - index * (0.12 / total)), 4)
        clips.append(
            ClipCandidate(
                clip_id=make_clip_id(video_id, start, end),
                video_id=video_id,
                start_time=start,
                end_time=end,
                transcript_excerpt="",
                engagement_score=score,
                reasons=[
                    f"Time-window clip: transcription found {heard}, "
                    "so there were no words to choose moments from.",
                    "Order follows the timeline, not a quality judgement. "
                    "Review this moment manually before publishing.",
                ],
                rank=index + 1,
                ranking_metadata=RankingMetadata(),
            )
        )

    return RankedClipCollection(
        video_id=video_id,
        clips=clips,
        elapsed_seconds=0.0,
    )


def _reconstruct_media(video_id: str) -> object:
    """Rebuild the canonical MediaObject for clip detection."""
    from infrastructure.storage.path_resolver import (
        default_resolver as default_path_resolver,
    )
    from orchestration.tasks.media_context import build_job_media

    video_artifact = default_path_resolver.resolve(
        "normalized_video", video_id, "master.mp4"
    )
    if not video_artifact.exists():
        for artifact in default_repository.get_artifacts(video_id):
            if artifact.artifact_type == "normalized_video":
                candidate = Path(artifact.file_path)
                if candidate.exists():
                    video_artifact = candidate
                    break

    if not video_artifact.exists():
        raise RuntimeError(
            "The prepared video file is missing; re-run the job to detect clips."
        )

    return build_job_media(video_id, str(video_artifact))


def _load_transcript(transcript_path: str) -> object | None:
    """Load a TranscriptResult from a JSON artifact file."""
    path = Path(transcript_path)
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        from services.transcription_engine.contracts.transcript_contracts import (
            TranscriptResult,
            TranscriptSegment,
        )

        segments_data = data.pop("segments", [])
        result = TranscriptResult(**data)
        result.segments = [TranscriptSegment(**s) for s in segments_data]
        return result
    except Exception:
        return None


def _requested_clip_count(job_config: dict[str, Any]) -> int:
    try:
        requested = int(
            job_config.get("clip_count") or cfg.DEFAULT_CLIP_COUNT
        )
    except (TypeError, ValueError):
        requested = int(cfg.DEFAULT_CLIP_COUNT)
    return max(1, min(requested, int(cfg.MAX_CLIP_COUNT)))


def _source_duration(job: Any, transcript: Any) -> float | None:
    for value in (
        getattr(transcript, "duration_seconds", None),
        getattr(job, "duration_seconds", None),
    ):
        try:
            duration = float(value)
        except (TypeError, ValueError):
            continue
        if duration > 0:
            return duration
    return None


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _v2_enabled(job_config: dict[str, Any]) -> bool:
    return _as_bool(
        job_config.get("v2_selection_enabled"),
        bool(cfg.V2_SELECTION_ENABLED),
    )


def _v2_fallback_enabled(job_config: dict[str, Any]) -> bool:
    return _as_bool(
        job_config.get("v2_legacy_fallback_enabled"),
        bool(cfg.V2_LEGACY_FALLBACK_ENABLED),
    )


def _legacy_collection(
    video_id: str,
    media: Any,
    transcript: Any,
    used_fallback: bool,
) -> RankedClipCollection:
    """Run the real legacy detector, or the no-speech time-window fallback."""
    if used_fallback:
        return _fallback_collection(
            video_id,
            getattr(transcript, "duration_seconds", None) or 0.0,
            _audio_classification(transcript),
        )
    result = detect_clips(
        media_obj=media,
        transcript_result=transcript,
    )
    if not result.success or result.result is None:
        raise RuntimeError(f"Clip detection failed: {result.error}")
    return result.result


def _prepare_production_clips(
    base_clips: list[ClipCandidate],
    *,
    requested_clips: int,
    direction: str,
    used_fallback: bool,
    selection_source: str,
    v2_failure: V2SelectionError | None,
) -> tuple[list[ClipCandidate], int, str | None]:
    """Apply direction, ordering, count policy, and the user-visible note."""
    clips = list(base_clips)
    if direction:
        clips = _apply_direction(clips, direction)

    if selection_source == "v2":
        # V2's selection order and count are decisions, not presentation
        # details. Preserve them; never re-sort by the legacy score.
        available_clips = len(clips)
        clips = clips[:requested_clips]
    else:
        available_clips = len(clips)
        clips = sorted(
            clips, key=lambda clip: clip.engagement_score, reverse=True
        )
        clips = _without_near_duplicates(clips)[:requested_clips]

    note: str | None = None
    if used_fallback:
        if len(clips) < requested_clips:
            note = (
                f"No speech was detected, so ReelIQ created "
                f"{len(clips)} reviewable time-window clip"
                f"{'' if len(clips) == 1 else 's'} instead of padding the "
                f"set to {requested_clips}. Review each moment before "
                f"publishing."
            )
        else:
            note = (
                f"No speech was detected, so ReelIQ created "
                f"{len(clips)} reviewable time-window clip"
                f"{'' if len(clips) == 1 else 's'} instead of "
                f"transcript-ranked highlights. Review each moment before "
                f"publishing."
            )
    elif selection_source == "v2":
        if len(clips) < requested_clips:
            note = (
                f"You asked for {requested_clips} clips. V2 selected "
                f"{len(clips)} standalone moment"
                f"{'' if len(clips) == 1 else 's'} after applying the "
                f"production duration, overlap, and diversity policy. "
                f"ReelIQ returned the available {len(clips)} instead of "
                f"adding filler clips."
            )
    elif len(clips) < requested_clips:
        context = (
            " after applying your focus instruction" if direction else ""
        )
        note = (
            f"You asked for {requested_clips} clips. Only "
            f"{len(clips)} standalone moment"
            f"{'' if len(clips) == 1 else 's'} passed the detector's "
            f"quality threshold{context}. ReelIQ returned the "
            f"available {len(clips)} instead of adding filler clips."
        )

    if v2_failure is not None and not used_fallback:
        fallback_note = (
            f"V2 selection failed at {v2_failure.stage} "
            f"({v2_failure.code}), so the legacy detector produced these "
            f"clips. Details: {v2_failure}"
        )
        note = f"{note} {fallback_note}".strip() if note else fallback_note

    return clips, available_clips, note


# Two clips sharing more than this share of the shorter one are one moment.
_DUPLICATE_OVERLAP = 0.5
# ...or when a lower-ranked clip brings little new: most of its content words
# were already heard in the clips selected before it (cycle-4 benchmark: 6 of
# 10 music clips were the same chorus again).
_DUPLICATE_WORDS = 0.7


def _without_near_duplicates(clips: list[ClipCandidate]) -> list[ClipCandidate]:
    """Keep the best-scored clip of each moment (input is sorted by score).

    The detector keeps overlapping alternatives on purpose; the set a creator
    receives should not contain the same moment twice.
    """
    kept: list[ClipCandidate] = []
    heard: set = set()
    for clip in clips:
        duplicate = any(
            min(clip.end_time, other.end_time) - max(clip.start_time, other.start_time)
            > _DUPLICATE_OVERLAP * min(clip.duration, other.duration)
            for other in kept
        ) or (kept and repeated_share(clip.transcript_excerpt, heard) >= _DUPLICATE_WORDS)
        if not duplicate:
            kept.append(clip)
            heard |= content_words(clip.transcript_excerpt)
    return kept


def _with_media_evidence(
    video_id: str,
    clips: list[ClipCandidate],
    transcript: Any,
    service: VideoIntelligenceGraphService,
    used_fallback: bool,
    warnings: list[str],
) -> list[ClipCandidate]:
    """Re-rank with measured VIG evidence; unchanged if the VIG is missing."""
    try:
        brain = service.load_all(video_id)
    except Exception as exc:
        warnings.append(f"Media evidence unavailable: {exc}")
        return clips
    evidence = MediaEvidence.from_brain(brain, transcript)
    if used_fallback:
        for clip in clips:
            aligned = align_windows_to_shots(
                [(clip.start_time, clip.end_time)], evidence.scene_cuts
            )
            if aligned and aligned[0] != (clip.start_time, clip.end_time):
                start, end = aligned[0]
                clip.start_time, clip.end_time = start, end
                clip.reasons = list(clip.reasons) + [
                    "Edges moved onto the nearest shot changes."
                ]
        return clips
    return apply_evidence(clips, evidence)


def _build_clip_dicts(
    clips: list[ClipCandidate],
    job_config: dict[str, Any],
    existing_records: list[Any],
) -> list[dict[str, Any]]:
    """Build production records, preserving prior user edits."""
    profile = str(
        job_config.get("profile") or cfg.DEFAULT_EXPORT_PROFILE
    )
    caption_style = str(
        job_config.get("caption_style") or cfg.DEFAULT_CAPTION_STYLE
    )
    edited = {
        record.clip_id: record
        for record in existing_records
        if record.edits_json or record.caption_text
    }

    clip_dicts: list[dict[str, Any]] = []
    for clip in clips:
        prior = edited.get(clip.clip_id)
        clip_dicts.append(
            {
                "clip_id": clip.clip_id,
                "rank": clip.rank,
                "start_time": clip.start_time,
                "end_time": clip.end_time,
                "engagement_score": clip.engagement_score,
                "transcript_excerpt": clip.transcript_excerpt,
                "reasons": clip.reasons,
                "segment_indices": clip.segment_indices,
                "ranking_metadata": clip.ranking_metadata.model_dump(),
                "caption_text": (
                    prior.caption_text
                    if prior is not None and prior.caption_text
                    else clip.transcript_excerpt
                ),
                "caption_style": (
                    prior.caption_style
                    if prior is not None and prior.caption_style
                    else caption_style
                ),
                "profile": (
                    prior.profile
                    if prior is not None and prior.profile
                    else profile
                ),
            }
        )
    return clip_dicts
