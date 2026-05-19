"""
transcription/segment_processor.py

Converts raw faster-whisper output into typed TranscriptSegment objects.

Responsibilities:
- Consume raw Whisper segment iterables WITHOUT materialising everything into RAM.
  faster-whisper returns a generator — we process one segment at a time.
- Produce deterministic segment_ids (sha256-derived, not random UUIDs).
- Apply timestamp alignment and clamping.
- Normalise text (whitespace, UTF-8 safety).
- Emit SegmentProcessedEvent per segment.
- Skip segments below minimum duration threshold.

NOT responsible for:
- SRT/VTT formatting (formatting/ module)
- Subtitle rendering (subtitle_engine)
- Clip scoring (clip_detection_engine)
"""
from __future__ import annotations

import unicodedata
from typing import Callable, Iterator, List, Optional

from ..contracts.transcript_contracts import (
    TranscriptSegment,
    TranscriptWord,
    make_segment_id,
)
from ..events.pipeline_events import (
    EventBus,
    SegmentProcessedEvent,
    default_bus,
)
from ..exceptions.transcription_errors import SegmentProcessingError
from ..logging_config import get_logger
from ..utils.timestamp_utils import align_segment_timestamps, compute_progress

logger = get_logger("transcription.segment_processor")


def normalise_text(text: str) -> str:
    """
    Normalise segment text for downstream consumption.
    - Collapse internal whitespace
    - Strip leading/trailing whitespace
    - NFC unicode normalisation (consistent code points)
    - Ensure UTF-8 safety (remove surrogates)

    This function is deterministic and idempotent.
    """
    # NFC normalisation for consistent unicode representation
    text = unicodedata.normalize("NFC", text)
    # Remove surrogate characters (can appear in some STT outputs)
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    # Collapse whitespace
    text = " ".join(text.split())
    return text.strip()


def process_word(raw_word: object, video_id: str) -> Optional[TranscriptWord]:
    """
    Convert a single faster-whisper WordTiming object to TranscriptWord.
    Returns None if the word is invalid (empty text, bad timing).

    faster-whisper WordTiming has: .word, .start, .end, .probability
    """
    try:
        word_text = getattr(raw_word, "word", "").strip()
        if not word_text:
            return None

        start = float(getattr(raw_word, "start", 0.0))
        end = float(getattr(raw_word, "end", start))
        probability = getattr(raw_word, "probability", None)

        confidence = float(probability) if probability is not None else None
        if confidence is not None:
            confidence = max(0.0, min(1.0, confidence))

        # Basic sanity: end must be >= start
        if end < start:
            end = start

        return TranscriptWord(
            word=word_text,
            start=start,
            end=end,
            confidence=confidence,
        )
    except Exception as exc:
        logger.debug(f"Skipping malformed word: {exc}")
        return None


def process_segment(
    raw_segment: object,
    video_id: str,
    segment_index: int,
    media_duration: float,
    min_segment_duration: float = 0.1,
) -> Optional[TranscriptSegment]:
    """
    Convert a single faster-whisper Segment to a typed TranscriptSegment.

    Returns None if the segment should be skipped (too short, empty text, bad timing).

    faster-whisper Segment has:
        .id, .seek, .start, .end, .text, .tokens, .avg_logprob,
        .compression_ratio, .no_speech_prob, .words (List[WordTiming] | None)
    """
    try:
        raw_text = getattr(raw_segment, "text", "")
        text = normalise_text(raw_text)

        if not text:
            logger.debug(
                f"Skipping empty segment at index {segment_index}",
                extra={"video_id": video_id, "stage": "segment_processing"},
            )
            return None

        raw_start = float(getattr(raw_segment, "start", 0.0))
        raw_end = float(getattr(raw_segment, "end", raw_start))

        start, end = align_segment_timestamps(raw_start, raw_end, media_duration, min_segment_duration)

        if (end - start) < min_segment_duration:
            logger.debug(
                f"Skipping too-short segment [{start:.2f}-{end:.2f}]",
                extra={"video_id": video_id, "stage": "segment_processing"},
            )
            return None

        # Confidence from avg_logprob (log probability → linear probability)
        avg_logprob = getattr(raw_segment, "avg_logprob", None)
        confidence: Optional[float] = None
        if avg_logprob is not None:
            import math
            # avg_logprob is typically in [-inf, 0]. Convert to [0, 1] heuristically.
            # Values above -0.2 → high confidence; below -1.0 → low confidence
            confidence = max(0.0, min(1.0, math.exp(avg_logprob)))

        # Word-level timestamps
        raw_words = getattr(raw_segment, "words", None) or []
        words: List[TranscriptWord] = []
        for raw_word in raw_words:
            word_obj = process_word(raw_word, video_id)
            if word_obj is not None:
                words.append(word_obj)

        return TranscriptSegment(
            segment_id=make_segment_id(video_id, segment_index),
            index=segment_index,
            start=start,
            end=end,
            text=text,
            confidence=confidence,
            words=words,
        )

    except Exception as exc:
        raise SegmentProcessingError(
            f"Failed to process segment {segment_index}: {exc}"
        ) from exc


def process_segments_streaming(
    raw_segments_iter: Iterator,
    video_id: str,
    media_duration: float,
    min_segment_duration: float = 0.1,
    event_bus: EventBus = default_bus,
    session_id: Optional[str] = None,
    job_id: Optional[str] = None,
) -> List[TranscriptSegment]:
    """
    Consume faster-whisper's segment generator ONE AT A TIME.

    Critical design point: faster-whisper returns a lazy generator.
    We must iterate it to drive transcription — it does NOT run ahead.
    We process each segment as it arrives to avoid accumulating raw objects in RAM.

    Emits SegmentProcessedEvent per valid segment for UI progress tracking.

    Returns a list of TranscriptSegment — the full transcript in memory,
    but only our compact typed objects, not faster-whisper internals.
    """
    segments: List[TranscriptSegment] = []
    raw_index = 0  # tracks all raw segments (including skipped)
    valid_index = 0  # tracks only accepted segments

    for raw_segment in raw_segments_iter:
        try:
            segment = process_segment(
                raw_segment=raw_segment,
                video_id=video_id,
                segment_index=valid_index,
                media_duration=media_duration,
                min_segment_duration=min_segment_duration,
            )

            raw_index += 1

            if segment is None:
                continue

            segments.append(segment)
            valid_index += 1

            progress = compute_progress(segment.end, media_duration)

            event_bus.emit(SegmentProcessedEvent(
                video_id=video_id,
                session_id=session_id,
                job_id=job_id,
                segment_index=valid_index - 1,
                segment_start=segment.start,
                segment_end=segment.end,
                segments_so_far=valid_index,
                progress=progress,
            ))

            logger.debug(
                f"Segment {valid_index}: [{segment.start:.2f}-{segment.end:.2f}] "
                f"{len(segment.text)} chars",
                extra={"video_id": video_id, "stage": "segment_processing"},
            )

        except SegmentProcessingError as exc:
            # Non-fatal — log and continue with remaining segments
            logger.warning(
                f"Segment {raw_index} processing error (skipped): {exc}",
                extra={"video_id": video_id, "stage": "segment_processing"},
            )
            raw_index += 1
            continue

    logger.info(
        f"Processed {valid_index} valid segments from {raw_index} raw segments",
        extra={"video_id": video_id, "stage": "segment_processing"},
    )

    return segments
