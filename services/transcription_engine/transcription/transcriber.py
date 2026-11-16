"""
transcription/transcriber.py

Core transcription orchestrator.

Responsibilities:
- Resolve audio source from MediaObject (prefer extracted WAV, fallback to video)
- Validate audio file exists and is non-empty
- Detect silent/empty audio before calling Whisper (saves time)
- Drive the faster-whisper transcription call
- Feed raw segment generator to segment_processor.process_segments_streaming()
- Emit pipeline events throughout
- Assemble TranscriptResult
- Clean up no temp files (we use the audio extracted by video_acquisition)

Threading model:
- This class is NOT thread-safe. One instance per transcription call.
- The WhisperModel is retrieved from the registry (process-level singleton).
- Multiple concurrent transcriptions should use multiprocessing (separate registries).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from ..config import TranscriptionConfig, default_config
from ..contracts.transcript_contracts import (
    TranscriptResult,
    make_transcript_id,
    make_segment_id,
    TranscriptionStatus,
)
from ..events.pipeline_events import (
    EventBus,
    EmptyAudioDetectedEvent,
    ModelLoadedEvent,
    ModelReusedEvent,
    TranscriptionCompletedEvent,
    TranscriptionFailedEvent,
    TranscriptionStartedEvent,
    default_bus,
)
from ..exceptions.transcription_errors import (
    AudioFileNotFoundError,
    EmptyAudioError,
    InvalidMediaObjectError,
    TranscriptionRuntimeError,
)
from ..logging_config import get_logger
from ..models.whisper_loader import ModelHandle, get_model
from .segment_processor import process_segments_streaming

logger = get_logger("transcription.transcriber")


def _resolve_audio_path(media_obj: object) -> Path:
    """
    Resolve the best audio source from a MediaObject.

    Priority:
    1. local_audio_path (WAV, 16kHz mono — extracted by video_acquisition)
       Preferred: pre-extracted audio is faster and already at Whisper's
       native sample rate. No FFmpeg overhead at transcription time.
    2. local_video_path (fallback — faster-whisper can read video containers)
       Whisper will extract audio internally. Slightly slower.

    Returns an absolute Path. Raises AudioFileNotFoundError if neither exists.
    """
    # Try extracted audio first
    audio_path_str = getattr(media_obj, "local_audio_path", None)
    if audio_path_str:
        p = Path(audio_path_str)
        if p.exists() and p.stat().st_size > 0:
            logger.debug(f"Using pre-extracted audio: {p.name}")
            return p
        else:
            logger.warning(
                f"local_audio_path set but file missing/empty: {audio_path_str}. "
                "Falling back to video file."
            )

    # Fallback to video file
    video_path_str = getattr(media_obj, "local_video_path", None)
    if video_path_str:
        p = Path(video_path_str)
        if p.exists() and p.stat().st_size > 0:
            logger.debug(f"Falling back to video file for audio: {p.name}")
            return p

    raise AudioFileNotFoundError(
        "Neither local_audio_path nor local_video_path is accessible. "
        "Ensure video_acquisition completed successfully before transcribing."
    )


def _check_audio_has_content(audio_path: Path, min_size_bytes: int = 4096) -> bool:
    """
    Quick sanity check: is the audio file large enough to contain speech?

    A 16kHz mono WAV file with 1 second of audio is ~32 KB.
    4 KB threshold filters out header-only or 0-byte files without running Whisper.

    NOTE: This is NOT a true silence detection pass. VAD filter inside Whisper
    handles actual silence during transcription. This is a cheap guard only.
    """
    try:
        return audio_path.stat().st_size >= min_size_bytes
    except OSError:
        return False


class Transcriber:
    """
    Orchestrates a single transcription job.

    Instantiate per-request. Model is shared via registry.

    Usage:
        transcriber = Transcriber(config, event_bus)
        result = transcriber.transcribe(media_obj, session_id, job_id)
    """

    def __init__(
        self,
        config: TranscriptionConfig = default_config,
        event_bus: EventBus = default_bus,
    ) -> None:
        self._config = config
        self._bus = event_bus

    def transcribe(
        self,
        media_obj: object,
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> TranscriptResult:
        """
        Full transcription pipeline for one MediaObject.

        Steps:
          1. Validate MediaObject state
          2. Resolve audio path
          3. Load/reuse model
          4. Call faster-whisper
          5. Stream segment processing
          6. Assemble TranscriptResult

        Raises TranscriptionError subclasses on failure.
        Callers (entrypoint.py) catch these and return TranscriptionStatus(success=False).
        """
        # ── Step 1: Validate MediaObject ───────────────────────────────────────
        video_id = getattr(media_obj, "video_id", None)
        if not video_id:
            raise InvalidMediaObjectError("MediaObject has no video_id")

        status = getattr(media_obj, "status", None)
        # Check for both enum value and string "ready"
        status_str = str(status).lower() if status else ""
        if "fail" in status_str:
            raise InvalidMediaObjectError(
                f"MediaObject is in FAILED state: {getattr(media_obj, 'error_message', 'unknown')}"
            )

        duration = float(getattr(media_obj, "duration_seconds", 0))
        title = getattr(media_obj, "title", "unknown")
        source_url = getattr(media_obj, "source_url", None)

        logger.info(
            f"Starting transcription: {title!r} ({duration:.0f}s)",
            extra={"video_id": video_id, "model_name": self._config.MODEL_NAME,
                   "stage": "transcription_start"},
        )

        # ── Step 2: Resolve audio ──────────────────────────────────────────────
        # Check if a pre-extracted WAV audio path was provided.
        # The "tuple index out of range" bug only occurs when the video has
        # no audio track at all (i.e. falling back to the video file).
        # If a pre-extracted audio file is given, skip the stream check
        # and proceed normally — the test relies on this path.
        had_pre_extracted_audio = bool(getattr(media_obj, "local_audio_path", None))

        audio_path = _resolve_audio_path(media_obj)

        # Only probe for an audio stream when falling back to the video file,
        # because that's the exact scenario that triggers Whisper's IndexError.
        if not had_pre_extracted_audio:
            import subprocess  # nosec: P100 - only invoking ffprobe
            try:
                result = subprocess.run(
                    ["ffprobe", "-v", "quiet", "-show_entries", "stream=codec_type",
                     "-of", "csv=p", str(audio_path)],
                    capture_output=True, text=True, timeout=10
                )
                has_audio = "audio" in result.stdout
            except Exception:
                has_audio = False

            if not has_audio:
                self._bus.emit(EmptyAudioDetectedEvent(
                    video_id=video_id, session_id=session_id,
                    job_id=job_id, audio_path=str(audio_path),
                ))
                # No audio stream — return empty transcript immediately
                # so the pipeline continues rather than crashing.
                transcript_id = make_transcript_id(video_id, self._config.MODEL_NAME)
                return TranscriptResult(
                    transcript_id=transcript_id,
                    video_id=video_id,
                    session_id=session_id,
                    job_id=job_id,
                    source_url=getattr(media_obj, 'source_url', None),
                    title=getattr(media_obj, 'title', 'unknown'),
                    duration_seconds=max(float(duration), 0.01),
                    language='en',
                    language_probability=1.0,
                    model_name=self._config.MODEL_NAME,
                    compute_type=self._config.COMPUTE_TYPE,
                    segments=[],
                    transcription_duration_seconds=0.0,
                    was_empty=True,
                )

        if not _check_audio_has_content(audio_path):
            self._bus.emit(EmptyAudioDetectedEvent(
                video_id=video_id, session_id=session_id,
                job_id=job_id, audio_path=str(audio_path),
            ))
            # No meaningful audio — return empty transcript so the pipeline
            # continues rather than crashing. Clips will be generated without
            # captions, which is a valid outcome for silent/videos without speech.
            transcript_id = make_transcript_id(video_id, self._config.MODEL_NAME)
            return TranscriptResult(
                transcript_id=transcript_id,
                video_id=video_id,
                session_id=session_id,
                job_id=job_id,
                source_url=getattr(media_obj, 'source_url', None),
                title=getattr(media_obj, 'title', 'unknown'),
                duration_seconds=max(float(duration), 0.01),
                language='en',
                language_probability=1.0,
                model_name=self._config.MODEL_NAME,
                compute_type=self._config.COMPUTE_TYPE,
                segments=[],
                transcription_duration_seconds=0.0,
                was_empty=True,
            )

        self._bus.emit(TranscriptionStartedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            audio_path=str(audio_path),
            duration_seconds=duration,
            model_name=self._config.MODEL_NAME,
        ))

        # ── Step 3: Load / reuse model ─────────────────────────────────────────
        was_loaded_before = self._is_model_cached()
        load_start = time.monotonic()
        handle: ModelHandle = get_model(self._config)
        load_duration = time.monotonic() - load_start

        if was_loaded_before:
            self._bus.emit(ModelReusedEvent(
                video_id=video_id, session_id=session_id,
                job_id=job_id, model_name=handle.model_name,
            ))
        else:
            self._bus.emit(ModelLoadedEvent(
                video_id=video_id, session_id=session_id, job_id=job_id,
                model_name=handle.model_name,
                device=handle.device,
                compute_type=handle.compute_type,
                load_duration_seconds=load_duration,
            ))

        # ── Step 4: Transcribe ─────────────────────────────────────────────────
        transcription_start = time.monotonic()

        def decode(vad: bool, prompt: str | None = None):
            try:
                segments_iter, info = handle.model.transcribe(
                    str(audio_path),
                    initial_prompt=prompt,
                    language=self._config.LANGUAGE,
                    beam_size=self._config.BEAM_SIZE,
                    best_of=self._config.BEST_OF,
                    temperature=self._config.TEMPERATURE,
                    word_timestamps=self._config.WORD_TIMESTAMPS,
                    vad_filter=vad,
                    vad_parameters={
                        "min_silence_duration_ms": self._config.VAD_MIN_SILENCE_DURATION_MS,
                    },
                )
            except Exception as exc:
                raise TranscriptionRuntimeError(
                    f"faster-whisper transcribe() failed: {exc}"
                ) from exc
            # segments_iter is a GENERATOR — drives transcription lazily
            counts: dict = {}
            decoded = process_segments_streaming(
                raw_segments_iter=segments_iter,
                video_id=video_id,
                media_duration=duration,
                min_segment_duration=self._config.MIN_SEGMENT_DURATION,
                event_bus=self._bus,
                session_id=session_id,
                job_id=job_id,
                stats=counts,
            )
            return decoded, info, counts

        used_vad = self._config.VAD_FILTER
        segments, info, annotations = decode(used_vad)
        vad_coverage = _speech_coverage(segments, duration)
        retried = (
            self._config.VAD_FILTER
            and duration >= self._config.VAD_RETRY_MIN_DURATION
            and vad_coverage < self._config.VAD_RETRY_MAX_COVERAGE
        )
        if retried:
            logger.info(
                f"VAD kept {vad_coverage:.0%} of the audio; decoding again "
                "without VAD (singing over music is often rejected by VAD)",
                extra={"video_id": video_id, "stage": "transcription"},
            )
            retry_segments, retry_info, retry_annotations = decode(False)
            if _speech_coverage(retry_segments, duration) > vad_coverage:
                segments, info = retry_segments, retry_info
                used_vad = False
            annotations = {
                key: annotations.get(key, 0) + retry_annotations.get(key, 0)
                for key in set(annotations) | set(retry_annotations)
            }
        segments, punctuation_repair = _repair_punctuation(
            segments, lambda: decode(used_vad, PUNCTUATION_PROMPT)[0], video_id)
        final_coverage = _speech_coverage(segments, duration)
        speech_detection = {
            "classification": _classify_audio(
                vad_coverage, final_coverage, retried, annotations,
                self._config.VAD_RETRY_MAX_COVERAGE,
            ),
            "method": "silero_vad+whisper_heuristic",
            "vad_speech_coverage": round(vad_coverage, 4),
            "final_speech_coverage": round(final_coverage, 4),
            "retried_without_vad": bool(retried),
            "annotations": annotations,
            "punctuation_repair": punctuation_repair,
            "decoder_version": DECODER_VERSION,
        }

        detected_language = getattr(info, "language", "unknown")
        language_prob = getattr(info, "language_probability", None)

        logger.info(
            f"Language detected: {detected_language} "
            f"(p={language_prob:.2f})" if language_prob else "(p=n/a)",
            extra={"video_id": video_id, "stage": "transcription"},
        )

        transcription_duration = time.monotonic() - transcription_start

        # ── Step 6: Assemble TranscriptResult ──────────────────────────────────
        transcript_id = make_transcript_id(video_id, self._config.MODEL_NAME)

        was_empty = len(segments) == 0
        if was_empty:
            logger.warning(
                "Transcription produced zero segments — audio may be silent",
                extra={"video_id": video_id, "stage": "transcription"},
            )

        result = TranscriptResult(
            transcript_id=transcript_id,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            source_url=source_url,
            title=title,
            duration_seconds=duration,
            language=detected_language,
            language_probability=float(language_prob) if language_prob else None,
            model_name=self._config.MODEL_NAME,
            compute_type=self._config.COMPUTE_TYPE,
            segments=segments,
            transcription_duration_seconds=transcription_duration,
            was_empty=was_empty,
            speech_detection=speech_detection,
        )

        self._bus.emit(TranscriptionCompletedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            transcript_id=transcript_id,
            segment_count=result.segment_count,
            word_count=result.word_count,
            language=detected_language,
            duration_seconds=duration,
            transcription_duration_seconds=transcription_duration,
        ))

        speed_ratio = duration / transcription_duration if transcription_duration > 0 else 0
        logger.info(
            f"Transcription complete: {result.segment_count} segments, "
            f"{result.word_count} words, "
            f"{transcription_duration:.1f}s wall-clock "
            f"({speed_ratio:.1f}x real-time)",
            extra={"video_id": video_id, "stage": "transcription_complete"},
        )

        return result

    def _is_model_cached(self) -> bool:
        """Check if the configured model is already in the registry (no disk I/O)."""
        from ..models.whisper_loader import _registry
        model_key = f"{self._config.MODEL_NAME}:{self._config.DEVICE}:{self._config.COMPUTE_TYPE}"
        return model_key in _registry._models


# Real podcast, cycle 5: Whisper base wrote 5 sentence ends in 2,419 words and
# then none for 14 minutes (deterministic: conditioning on its own unpunctuated
# text). A punctuated initial prompt gave 269 with 99.8% of the word count. As a
# default the prompt changed 3-10% of words and cut punctuation on a normal
# interview (96 -> 67), so it is used only to repair a collapsed transcript.
# shortcut: thresholds from 3 videos; recalibrate against reference captions.
PUNCTUATION_PROMPT = "Hello, and welcome. Today we talk about it. Okay? Yes. Let us begin."
# Bump whenever decoding changes what a transcript contains: a retry reuses a
# saved transcript only when it was made by the same model, compute type and
# decoder version (cycle 5: retries kept pre-repair, unpunctuated transcripts).
DECODER_VERSION = 2   # 2 = punctuation repair
PUNCTUATION_MIN_WORDS = 300          # too little text to judge below this
PUNCTUATION_MAX_WORDS_PER_END = 60   # normal speech here: 9-15 words per sentence end
PUNCTUATION_MAX_WORD_CHANGE = 0.05   # the repair must keep the word count within 5%


def _punctuation_stats(segments: list) -> tuple[int, int]:
    text = " ".join(s.text for s in segments)
    return len(text.split()), sum(text.count(c) for c in ".?!")


def _repair_punctuation(segments: list, redecode, video_id: str) -> tuple[list, dict]:
    """Decode once more with a punctuated prompt when the transcript lost its
    sentence ends; keep the repair only if it punctuates and keeps the words."""
    words, ends = _punctuation_stats(segments)
    report = {"applied": False, "words": words, "sentence_ends": ends}
    if words < PUNCTUATION_MIN_WORDS or words <= PUNCTUATION_MAX_WORDS_PER_END * max(ends, 1):
        return segments, report
    retry = redecode()
    retry_words, retry_ends = _punctuation_stats(retry)
    report.update(retried=True, retry_words=retry_words, retry_sentence_ends=retry_ends)
    if retry_ends > ends and abs(retry_words - words) <= PUNCTUATION_MAX_WORD_CHANGE * words:
        report["applied"] = True
        segments = retry
    logger.info(
        f"Transcript had {ends} sentence ends in {words} words; punctuated re-decode "
        f"{'kept' if report['applied'] else 'rejected'} ({retry_ends} in {retry_words})",
        extra={"video_id": video_id, "stage": "transcription"},
    )
    return segments, report


def _speech_coverage(segments: list, duration: float) -> float:
    """Share of the media covered by kept transcript segments."""
    if duration <= 0:
        return 0.0
    return min(1.0, sum(max(0.0, s.end - s.start) for s in segments) / duration)


def _classify_audio(
    vad_coverage: float,
    final_coverage: float,
    retried: bool,
    annotations: dict,
    threshold: float,
) -> str:
    """Name what the audio most likely holds, from VAD and Whisper evidence.

    shortcut: no dedicated music/speech classifier; Whisper's "[Music]"
    annotations and the VAD-vs-no-VAD gap stand in for one. Upgrade to an
    audio-event model (e.g. PANNs/YAMNet) when this needs to be reliable.
    """
    music_heard = annotations.get("music", 0) + annotations.get("music_marked_lyrics", 0) > 0
    if final_coverage <= 0:
        return "instrumental_music" if music_heard else "no_speech"
    if not retried:
        return "speech"
    if final_coverage > vad_coverage and final_coverage >= threshold:
        # VAD rejected it, Whisper still heard words: singing or talk over music.
        return "vocals_or_speech_over_music"
    return "sparse_speech"
