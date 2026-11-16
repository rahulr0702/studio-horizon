"""Transcription task — converts audio to text and seeds the Video Brain.

The transcript, content routing, metadata, and feature layer are persisted
before the intelligence stage runs. Downstream intelligence engines require
these layers and previously received an empty graph. Timed words and any
explicit speaker labels are preserved in the persisted transcript layer.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from celery import shared_task

from infrastructure.config import default_infra_config as cfg
from infrastructure.lifecycle.job_tracker import default_job_tracker
from infrastructure.observability.storage_logger import default_storage_logger
from infrastructure.storage.path_resolver import (
    default_resolver as default_path_resolver,
)
from services.transcription_engine.contracts.transcript_contracts import (
    TranscriptResult,
)
from services.transcription_engine.entrypoint import transcribe
from services.video_acquisition.contracts.media_contracts import MediaObject
from services.video_intelligence_graph.models import (
    TranscriptSegment as GraphTranscriptSegment,
    TranscriptWord as GraphTranscriptWord,
)

from .base import HorizonTask
from .dispatch import dispatch_next


@shared_task(
    base=HorizonTask,
    bind=True,
    name="orchestration.tasks.transcription.transcribe",
    stage_name="transcription",
)
def transcribe_media(
    self,
    video_id: str,
    video_path: str,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """Transcribe audio and persist the initial intelligence layers."""
    from orchestration.tasks.intelligence import (
        run_intelligence_pipeline as next_task,
    )

    start = time.monotonic()

    try:
        default_job_tracker.update(
            video_id,
            progress=20.0,
            current_stage="transcription",
        )
        media = _build_media_object(video_id, video_path, audio_path)

        transcript_json_path = default_path_resolver.resolve(
            "transcript_json", video_id, f"{video_id}.json"
        )

        # Idempotent reuse when a completed transcript already exists. The
        # VIG must be refreshed from the cached artifact before intelligence
        # runs; a previous run may have persisted an empty or stale transcript.
        if transcript_json_path.exists():
            cached_result = _reuse_transcript(video_id, transcript_json_path)
            if cached_result is not None:
                try:
                    cached_transcript, speaker_labels = _load_cached_transcript(
                        video_id, transcript_json_path
                    )
                except Exception as exc:
                    default_storage_logger.warning(
                        "Cached transcript ignored — artifact could not be reconstructed",
                        video_id=video_id,
                        artifact_path=str(transcript_json_path),
                        stage="transcription",
                        reason="cache_reconstruction_error",
                        error=str(exc),
                    )
                else:
                    try:
                        _persist_video_brain(
                            video_id,
                            cached_transcript,
                            speaker_labels=speaker_labels,
                        )
                    except Exception as exc:
                        default_storage_logger.error(
                            "Cached transcript VIG refresh failed",
                            exc_info=True,
                            video_id=video_id,
                            artifact_path=str(transcript_json_path),
                            stage="transcription",
                            reason="cached_transcript_vig_refresh_error",
                            error=str(exc),
                        )
                        raise

                    default_storage_logger.info(
                        "VIG transcript refreshed from cached artifact",
                        video_id=video_id,
                        artifact_path=str(transcript_json_path),
                        stage="transcription",
                        reason="cached_transcript_vig_refresh",
                        segment_count=len(cached_transcript.segments),
                        word_count=cached_transcript.word_count,
                    )
                    duration_ms = (time.monotonic() - start) * 1000
                    cached_result["duration_ms"] = duration_ms
                    cached_result["transcript_path"] = str(transcript_json_path)
                    dispatch_next(
                        next_task,
                        video_id=video_id,
                        transcript_path=str(transcript_json_path),
                    )
                    return cached_result

        result = transcribe(
            media_obj=media,
            save_srt_file=True,
            save_vtt_file=True,
            save_json_file=True,
        )

        if not result.success:
            raise RuntimeError(f"Transcription failed: {result.error}")

        transcript = result.result
        _persist_video_brain(video_id, transcript)

        base_path = cfg.TRANSCRIPT_DIR / video_id
        transcript_artifact_path = transcript_json_path
        for suffix, mime in [
            (".json", "application/json"),
            (".srt", "text/plain"),
            (".vtt", "text/vtt"),
        ]:
            path = base_path.with_suffix(suffix)
            if not path.exists():
                continue
            artifact_path = default_path_resolver.resolve(
                "transcript_json"
                if suffix == ".json"
                else "transcript_srt"
                if suffix == ".srt"
                else "transcript_vtt",
                video_id,
                path.name,
            )
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(path), str(artifact_path))
            if suffix == ".json":
                transcript_artifact_path = artifact_path
            default_job_tracker.register_artifact(
                video_id=video_id,
                artifact_type=f"transcript_{suffix.lstrip('.')}",
                file_path=str(artifact_path),
                file_size_bytes=artifact_path.stat().st_size,
                mime_type=mime,
            )

        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.update(
            video_id,
            progress=50.0,
            current_stage="transcription",
        )

        result_dict: dict[str, Any] = {
            "success": True,
            "video_id": video_id,
            "segment_count": len(transcript.segments),
            "full_text_length": len(transcript.full_text)
            if transcript.full_text
            else 0,
            "was_empty": bool(transcript.was_empty),
            "transcript_path": str(transcript_artifact_path),
            "duration_ms": duration_ms,
            "error": None,
        }

        dispatch_next(
            next_task,
            video_id=video_id,
            transcript_path=str(transcript_artifact_path),
        )
        return result_dict

    except Exception as exc:
        duration_ms = (time.monotonic() - start) * 1000
        default_job_tracker.fail(video_id, f"Transcription failed: {exc}")
        return {
            "success": False,
            "video_id": video_id,
            "segment_count": 0,
            "full_text_length": 0,
            "duration_ms": duration_ms,
            "error": str(exc),
        }


_TIMESTAMP_EPSILON = 1e-6


def _coerce_finite_float(value: Any, *, label: str) -> float:
    """Return a finite float or raise a descriptive validation error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _normalise_speaker(value: Any) -> str | None:
    """Keep an explicit speaker label, treating blank/non-string values as absent."""
    if not isinstance(value, str):
        return None
    label = value.strip()
    return label or None


def _build_graph_words(
    segment: Any,
    *,
    video_id: str,
    segment_index: int,
    segment_start: float,
    segment_end: float,
) -> list[GraphTranscriptWord]:
    """Map source word timings into VIG words, skipping malformed entries.

    Word timestamps must be finite, non-negative, ordered within the segment,
    and contained by the source segment. A malformed word is dropped with a
    structured warning rather than fabricating or clamping its timestamps.
    """
    raw_words = getattr(segment, "words", None) or []
    if not isinstance(raw_words, (list, tuple)):
        default_storage_logger.warning(
            "Transcript segment words are not a list; persisting without words",
            video_id=video_id,
            stage="transcription",
            segment_index=segment_index,
            reason="invalid_words_container",
        )
        return []

    graph_words: list[GraphTranscriptWord] = []
    previous_start: float | None = None

    for word_index, word in enumerate(raw_words):
        try:
            word_text = getattr(word, "word", None)
            if not isinstance(word_text, str) or not word_text.strip():
                raise ValueError("word text is missing or empty")

            start = _coerce_finite_float(
                getattr(word, "start", None),
                label="word start",
            )
            end = _coerce_finite_float(
                getattr(word, "end", None),
                label="word end",
            )
            if start < 0.0 or end < 0.0:
                raise ValueError("word timestamps must be non-negative")
            if end < start:
                raise ValueError("word end precedes start")
            if start < segment_start - _TIMESTAMP_EPSILON:
                raise ValueError("word starts before its segment")
            if end > segment_end + _TIMESTAMP_EPSILON:
                raise ValueError("word ends after its segment")
            if (
                previous_start is not None
                and start < previous_start - _TIMESTAMP_EPSILON
            ):
                raise ValueError("word timestamps are out of order")

            raw_confidence = getattr(word, "confidence", None)
            if raw_confidence is None:
                # The VIG schema requires a confidence value. Its documented
                # default is 1.0 when the ASR word did not provide one.
                confidence = 1.0
            else:
                confidence = _coerce_finite_float(
                    raw_confidence,
                    label="word confidence",
                )
                if not 0.0 <= confidence <= 1.0:
                    raise ValueError("word confidence must be between 0 and 1")

            graph_words.append(
                GraphTranscriptWord(
                    word=word_text,
                    start=start,
                    end=end,
                    confidence=confidence,
                )
            )
            previous_start = start
        except Exception as exc:
            default_storage_logger.warning(
                "Skipping invalid transcript word",
                video_id=video_id,
                stage="transcription",
                segment_index=segment_index,
                word_index=word_index,
                error=str(exc),
            )

    return graph_words


def _build_graph_segment(
    segment: Any,
    *,
    video_id: str,
    segment_index: int,
    speaker_labels: Mapping[int, str] | None = None,
) -> GraphTranscriptSegment:
    """Map one source transcript segment to its VIG representation."""
    text = getattr(segment, "text", None)
    if not isinstance(text, str):
        raise ValueError(f"Segment {segment_index}: text must be a string")

    start = _coerce_finite_float(
        getattr(segment, "start", None),
        label=f"Segment {segment_index} start",
    )
    end = _coerce_finite_float(
        getattr(segment, "end", None),
        label=f"Segment {segment_index} end",
    )
    if start < 0.0 or end < 0.0:
        raise ValueError(f"Segment {segment_index}: timestamps must be non-negative")
    if end < start:
        raise ValueError(f"Segment {segment_index}: end precedes start")

    raw_confidence = getattr(segment, "confidence", None)
    if raw_confidence is None:
        confidence = 1.0
    else:
        confidence = _coerce_finite_float(
            raw_confidence,
            label=f"Segment {segment_index} confidence",
        )
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(
                f"Segment {segment_index}: confidence must be between 0 and 1"
            )

    speaker = _normalise_speaker(getattr(segment, "speaker", None))
    if speaker is None and speaker_labels is not None:
        speaker = _normalise_speaker(speaker_labels.get(segment_index))

    return GraphTranscriptSegment(
        text=text,
        start=start,
        end=end,
        speaker=speaker,
        words=_build_graph_words(
            segment,
            video_id=video_id,
            segment_index=segment_index,
            segment_start=start,
            segment_end=end,
        ),
        confidence=confidence,
    )


def _source_word_count(segments: list[Any]) -> int:
    """Mirror TranscriptResult.word_count for transcript-like objects."""
    total = 0
    for segment in segments:
        words = getattr(segment, "words", None) or []
        if words:
            total += len(words)
        else:
            total += len(str(getattr(segment, "text", "")).split())
    return total


def _source_full_text(segments: list[Any]) -> str:
    """Mirror TranscriptResult.full_text for transcript-like objects."""
    return " ".join(
        " ".join(str(getattr(segment, "text", "")).split())
        for segment in segments
    )


def _persist_video_brain(
    video_id: str,
    transcript: Any,
    *,
    speaker_labels: Mapping[int, str] | None = None,
) -> None:
    """Persist transcript, metadata, features, and content routing layers."""
    from infrastructure.database.repository import default_repository
    from services.content_type_router.router import ContentTypeRouter
    from services.video_intelligence_graph.models import (
        FeatureLayer,
        GraphMetadata,
        TranscriptLayer,
        VideoBrain,
    )
    from services.video_intelligence_graph.service import (
        VideoIntelligenceGraphService,
    )

    job = default_repository.get_job(video_id)
    service = VideoIntelligenceGraphService(repo=default_repository)

    metadata = GraphMetadata(
        video_id=video_id,
        source_url=getattr(job, "source_url", None),
        source_type=getattr(job, "source_type", "local") or "local",
        title=getattr(job, "title", None) or getattr(transcript, "title", None),
        duration_seconds=getattr(transcript, "duration_seconds", None),
        language=getattr(transcript, "language", None),
    )
    service.save_metadata(video_id, metadata)

    segments = list(getattr(transcript, "segments", None) or [])
    graph_segments = [
        _build_graph_segment(
            segment,
            video_id=video_id,
            segment_index=index,
            speaker_labels=speaker_labels,
        )
        for index, segment in enumerate(segments)
    ]

    full_text = getattr(transcript, "full_text", None)
    if full_text is None:
        full_text = _source_full_text(segments)
    if not isinstance(full_text, str):
        raise ValueError("Transcript full_text must be a string")

    word_count = getattr(transcript, "word_count", None)
    if word_count is None:
        word_count = _source_word_count(segments)

    transcript_layer = TranscriptLayer(
        segments=graph_segments,
        full_text=full_text,
        word_count=int(word_count or 0),
        language=getattr(transcript, "language", None),
    )
    service.save_transcript(video_id, transcript_layer)

    # Transcription only seeds the graph. Media-signal extraction runs in the
    # next stage and is the sole producer of measured feature values. Persist
    # an explicit not-run placeholder instead of synthetic ratios so no
    # consumer can mistake this layer for a completed zero-signal analysis.
    # A completed layer from an earlier run is preserved: re-transcribing
    # must not downgrade real feature measurements before extraction runs.
    existing_features = service.load_features(video_id)
    if (
        existing_features is not None
        and existing_features.has_usable_analysis
    ):
        features = existing_features
    else:
        features = FeatureLayer(
            analysis_status="not_run",
            analysis_method="transcription_seed",
            analysis_limitations=[
                "Audio and visual feature extraction has not run yet. This "
                "placeholder is not a measured zero-signal result."
            ],
        )
        service.save_features(video_id, features)

    routing = ContentTypeRouter().route(
        VideoBrain.assemble(
            video_id=video_id,
            metadata=metadata,
            transcript=transcript_layer,
            features=features,
        )
    )
    service.save_routing(video_id, routing)


def _build_media_object(
    video_id: str, video_path: str, audio_path: str | None
) -> MediaObject:
    """Build a valid MediaObject from the persisted job for transcription."""
    from orchestration.tasks.media_context import build_job_media

    return build_job_media(video_id, video_path, audio_path)


def _load_cached_transcript(
    video_id: str,
    json_path: Path,
) -> tuple[TranscriptResult, dict[int, str]]:
    """Validate a cached transcript and retain explicit speaker labels.

    ``TranscriptResult`` is the canonical source contract and does not carry a
    segment-level speaker field. Speaker labels are therefore read from the
    raw artifact separately when a producer has explicitly supplied them.
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Cached transcript JSON must be an object")

    transcript = TranscriptResult.model_validate(data)
    if transcript.video_id != video_id:
        raise ValueError(
            "Cached transcript belongs to a different video: "
            f"{transcript.video_id!r} != {video_id!r}"
        )

    speaker_labels: dict[int, str] = {}
    raw_segments = data.get("segments", [])
    if isinstance(raw_segments, list):
        for index, raw_segment in enumerate(raw_segments):
            if not isinstance(raw_segment, dict):
                continue
            speaker = _normalise_speaker(raw_segment.get("speaker"))
            if speaker is not None:
                speaker_labels[index] = speaker

    return transcript, speaker_labels


def _reuse_transcript(video_id: str, json_path: Path) -> dict[str, Any] | None:
    """Reuse a previously-transcribed transcript artifact."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Cached transcript JSON must be an object")

        raw_segments = data.get("segments", [])
        if not isinstance(raw_segments, list):
            raise ValueError("Cached transcript segments must be a list")
        segment_count = len(raw_segments)

        full_text = data.get("full_text")
        if full_text is None:
            full_text = " ".join(
                " ".join(str(segment.get("text", "")).split())
                for segment in raw_segments
                if isinstance(segment, dict)
            )
        if not isinstance(full_text, str):
            raise ValueError("Cached transcript full_text must be a string")

        # A cached transcript is only reusable when it covers the real source
        # duration. Older/buggy runs could save a transcript capped at a tiny
        # duration; silently reusing it would truncate the project forever.
        from infrastructure.database.repository import default_repository

        job = default_repository.get_job(video_id)
        job_duration = float(getattr(job, "duration_seconds", 0.0) or 0.0)
        cached_duration = float(data.get("duration_seconds", 0.0) or 0.0)
        if job_duration > 1.0 and (
            cached_duration <= 0
            or abs(cached_duration - job_duration) > max(2.0, job_duration * 0.1)
        ):
            default_storage_logger.info(
                "Cached transcript ignored — duration does not match source",
                video_id=video_id,
                artifact_path=str(json_path),
                stage="transcription",
                reason="duration_mismatch",
                cached_duration=cached_duration,
                job_duration=job_duration,
            )
            return None

        # Reuse only what the current decoder would produce (cycle 5: retries kept
        # transcripts from before the punctuation repair).
        from services.transcription_engine.config import TranscriptionConfig
        from services.transcription_engine.transcription.transcriber import DECODER_VERSION

        made_by = (data.get("model_name"), data.get("compute_type"),
                   (data.get("speech_detection") or {}).get("decoder_version"))
        current = (TranscriptionConfig.MODEL_NAME, TranscriptionConfig.COMPUTE_TYPE, DECODER_VERSION)
        if made_by != current:
            default_storage_logger.info(
                "Cached transcript ignored — made by a different decoder",
                video_id=video_id,
                artifact_path=str(json_path),
                stage="transcription",
                reason="decoder_mismatch",
                cached=str(made_by),
                current=str(current),
            )
            return None

        default_storage_logger.info(
            "Transcription skipped — transcript artifact exists",
            video_id=video_id,
            artifact_path=str(json_path),
            stage="transcription",
            reason="idempotent_reuse",
            segment_count=segment_count,
        )
        default_job_tracker.update(
            video_id,
            progress=50.0,
            current_stage="transcription",
        )
        return {
            "success": True,
            "video_id": video_id,
            "segment_count": segment_count,
            "full_text_length": len(full_text),
            "was_empty": bool(data.get("was_empty", segment_count == 0)),
            "transcript_path": str(json_path),
            "duration_ms": 0.0,
            "error": None,
        }
    except Exception as exc:
        default_storage_logger.warning(
            "Cached transcript ignored — artifact could not be read",
            video_id=video_id,
            artifact_path=str(json_path),
            stage="transcription",
            reason="cache_read_error",
            error=str(exc),
        )
        return None
