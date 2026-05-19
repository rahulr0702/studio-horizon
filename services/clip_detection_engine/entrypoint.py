"""
entrypoint.py

Public API for clip_detection_engine.
The ONLY file downstream services should import from.

Usage:
    from services.clip_detection_engine.entrypoint import detect_clips

    result: ClipDetectionStatus = detect_clips(media_obj, transcript_result)

    if result.success:
        collection = result.result
        for clip in collection.top_clips(5):
            print(f"#{clip.rank}: {clip.start_time:.1f}s-{clip.end_time:.1f}s  "
                  f"score={clip.engagement_score:.3f}")
    else:
        print(f"Failed: {result.error}")
"""

from __future__ import annotations

import time
from typing import Optional

from ..transcription_engine.contracts.transcript_contracts import TranscriptResult
from ..video_acquisition.contracts.media_contracts import MediaObject

from .config import ClipDetectionConfig, default_config
from .contracts.clip_contracts import ClipDetectionStatus, RankedClipCollection
from .clip_detection_errors import (
    ClipDetectionError,
    EmptyTranscriptError,
    InvalidMediaObjectError,
    InvalidTranscriptError,
    NoClipsFoundError,
)
from .logging_config import configure_logging, get_logger
from .pipeline_events import (
    ClipDetectionCompletedEvent,
    ClipDetectionFailedEvent,
    ClipDetectionStartedEvent,
    EventBus,
    RankingCompleteEvent,
    default_bus,
)
from .segmentation.clip_generator import ClipGenerator
from .ranking.clip_ranker import ClipRanker

configure_logging()
logger = get_logger("entrypoint")


def detect_clips(
    media_obj: object,
    transcript_result: object,
    config: ClipDetectionConfig = default_config,
    event_bus: EventBus = default_bus,
    session_id: Optional[str] = None,
    job_id: Optional[str] = None,
) -> ClipDetectionStatus:
    """
    Run the full clip detection pipeline with production-grade observability.

    Produces comprehensive candidate exploration before ranking/filtering.

    Args:
        media_obj:        MediaObject from video_acquisition.entrypoint.
        transcript_result: TranscriptResult from transcription_engine.entrypoint.
        config:           ClipDetectionConfig (env-backed, uses defaults if omitted).
        event_bus:        EventBus for progress events (UI, orchestration, WebSocket).
        session_id:       Optional session ID for cross-pipeline tracing.
        job_id:           Optional job ID for orchestration.

    Returns:
        ClipDetectionStatus — NEVER raises. All errors are captured in .error.
    """
    video_id = getattr(media_obj, "video_id", "unknown")
    start = time.monotonic()
    total_raw_clips = 0

    config.validate()
    config.load_hook_phrases_from_env()

    try:
        _validate_inputs(media_obj, transcript_result)

        media_obj = _ensure_media_object(media_obj)
        transcript = _ensure_transcript_result(transcript_result)

        n_segments = len(transcript.segments)
        logger.info(
            f"Starting clip detection: {n_segments} segments, "
            f"{transcript.duration_seconds:.0f}s video",
            extra={"video_id": video_id, "stage": "init"},
        )

        event_bus.emit(ClipDetectionStartedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            segment_count=n_segments,
            duration_seconds=transcript.duration_seconds,
        ))

        generator = ClipGenerator(config=config)
        ranker = ClipRanker(config=config)

        clips = generator.generate(transcript, video_id)
        total_raw_clips = len(clips)

        if not clips:
            raise NoClipsFoundError(
                f"No viable clips detected for video {video_id} "
                f"({n_segments} segments processed)"
            )

        # Log clip diversity stats before ranking
        if clips:
            durations = [c.duration for c in clips]
            scores = [c.engagement_score for c in clips]
            logger.info(
                f"Pre-rank clip pool: {len(clips)} candidates, "
                f"durations=[{min(durations):.0f}-{max(durations):.0f}]s, "
                f"scores=[{min(scores):.3f}-{max(scores):.3f}]",
                extra={"video_id": video_id, "stage": "pre_rank"},
            )

        event_bus.emit(RankingCompleteEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            total_clips=len(clips),
            top_score=max(c.engagement_score for c in clips) if clips else 0.0,
        ))

        # Recompute metadata for viral scoring
        _, metadata = _recompute_metadata_for_ranking(generator, transcript)

        ranked = ranker.rank(clips, segment_metadata=metadata)

        elapsed = time.monotonic() - start
        collection = ranker.to_collection(
            ranked, video_id, elapsed_seconds=elapsed
        )

        # Final observability log
        if ranked:
            final_scores = [c.engagement_score for c in ranked]
            final_durations = [c.duration for c in ranked]
            logger.info(
                f"Clip detection complete: {len(ranked)} ranked clips "
                f"(explored {total_raw_clips} candidates) "
                f"in {elapsed:.2f}s | "
                f"scores=[{min(final_scores):.3f}, {max(final_scores):.3f}] "
                f"mean={sum(final_scores)/len(final_scores):.3f} | "
                f"durations=[{min(final_durations):.0f}-{max(final_durations):.0f}]s",
                extra={
                    "video_id": video_id,
                    "stage": "entrypoint_complete",
                    "total_raw_clips": total_raw_clips,
                    "ranked_clips": len(ranked),
                },
            )
        else:
            logger.warning(
                f"Clip detection completed but no clips survived ranking "
                f"(explored {total_raw_clips} candidates)",
                extra={"video_id": video_id, "stage": "entrypoint_complete"},
            )

        event_bus.emit(ClipDetectionCompletedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            clip_count=len(ranked),
            total_duration_seconds=collection.total_duration_seconds,
            top_engagement_score=ranked[0].engagement_score if ranked else 0.0,
            detection_duration_seconds=elapsed,
        ))

        return ClipDetectionStatus(
            success=True,
            result=collection,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
        )

    except ClipDetectionError as exc:
        logger.error(
            f"Clip detection failed: {exc}",
            extra={
                "video_id": video_id,
                "stage": "entrypoint",
                "total_raw_clips": total_raw_clips,
            },
            exc_info=True,
        )
        event_bus.emit(ClipDetectionFailedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            error=str(exc),
            error_type=type(exc).__name__,
            recoverable=exc.recoverable,
        ))
        return ClipDetectionStatus(
            success=False,
            error=str(exc),
            error_type=type(exc).__name__,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
        )
    except Exception as exc:
        logger.error(
            f"Unexpected error in clip detection: {exc}",
            extra={
                "video_id": video_id,
                "stage": "entrypoint",
                "total_raw_clips": total_raw_clips,
            },
            exc_info=True,
        )
        event_bus.emit(ClipDetectionFailedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            error=str(exc),
            error_type=type(exc).__name__,
            recoverable=False,
        ))
        return ClipDetectionStatus(
            success=False,
            error=f"Unexpected: {exc}",
            error_type=type(exc).__name__,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
        )


def _validate_inputs(media_obj: object, transcript_result: object) -> None:
    """Validate MediaObject and TranscriptResult before processing."""
    if media_obj is None or transcript_result is None:
        raise InvalidMediaObjectError("media_obj and transcript_result are required")

    media_status = getattr(media_obj, "status", None)
    if media_status is not None and media_status == "failed":
        error_msg = getattr(media_obj, "error_message", "unknown")
        raise InvalidMediaObjectError(
            f"MediaObject is in FAILED state: {error_msg}"
        )

    segments = getattr(transcript_result, "segments", None)
    if segments is None:
        raise InvalidTranscriptError("TranscriptResult has no segments attribute")

    if len(segments) == 0:
        raise EmptyTranscriptError("Transcript has no segments — cannot detect clips")


def _ensure_media_object(obj: object) -> MediaObject:
    """Coerce to MediaObject if needed."""
    if isinstance(obj, MediaObject):
        return obj
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
        return MediaObject(**data)
    raise InvalidMediaObjectError(f"Cannot coerce {type(obj).__name__} to MediaObject")


def _ensure_transcript_result(obj: object) -> TranscriptResult:
    """Coerce to TranscriptResult if needed."""
    if isinstance(obj, TranscriptResult):
        return obj
    if hasattr(obj, "model_dump"):
        data = obj.model_dump()
        if "segments" in data:
            from ..transcription_engine.contracts.transcript_contracts import TranscriptSegment
            segments_data = data.pop("segments", [])
            result = TranscriptResult(**data)
            result.segments = [TranscriptSegment(**s) for s in segments_data]
            return result
        return TranscriptResult(**data)
    raise InvalidTranscriptError(f"Cannot coerce {type(obj).__name__} to TranscriptResult")


def _recompute_metadata_for_ranking(
    generator: ClipGenerator, transcript: TranscriptResult
):
    """Recompute per-segment metadata for viral scoring during ranking."""
    segment_timings = [(s.start, s.end) for s in transcript.segments]
    words_per_second = [s.words_per_second for s in transcript.segments]
    texts = [s.text_normalised for s in transcript.segments]
    _, metadata = generator.scorer.score_segments_with_metadata(
        segment_timings, words_per_second, texts
    )
    return _, metadata
