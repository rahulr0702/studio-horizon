"""
entrypoint.py

Public API for transcription_engine.
The ONLY file downstream services should import from.

Usage:
    from services.transcription_engine import transcribe, TranscriptionStatus

    result: TranscriptionStatus = transcribe(media_obj)

    if result.success:
        transcript = result.result
        print(transcript.full_text)
        print(transcript.segment_count)
    else:
        print(f"Failed: {result.error}")

The function is synchronous by design.
Async wrappers (asyncio.to_thread) should be added at the orchestration layer,
not here — this keeps the transcription core simple and testable.

Output files:
  - {TRANSCRIPT_DIR}/{video_id}.json    — full transcript (always written on success)
  - {TRANSCRIPT_DIR}/{video_id}.srt     — SRT subtitles (optional, default: True)
  - {TRANSCRIPT_DIR}/{video_id}.vtt     — WebVTT subtitles (optional, default: True)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from .config import TranscriptionConfig, default_config
from .contracts.transcript_contracts import TranscriptResult, TranscriptionStatus
from .events.pipeline_events import EventBus, TranscriptionFailedEvent, default_bus
from .exceptions.transcription_errors import TranscriptionError
from .formatting.srt_generator import save_srt
from .formatting.transcript_formatter import save_json
from .formatting.vtt_generator import save_vtt
from .logging_config import configure_logging, get_logger
from .transcription.transcriber import Transcriber

configure_logging()
logger = get_logger("entrypoint")


def transcribe(
    media_obj: object,
    config: TranscriptionConfig = default_config,
    event_bus: EventBus = default_bus,
    session_id: Optional[str] = None,
    job_id: Optional[str] = None,
    save_srt_file: bool = True,
    save_vtt_file: bool = True,
    save_json_file: bool = True,
) -> TranscriptionStatus:
    """
    Transcribe a MediaObject produced by video_acquisition.

    Args:
        media_obj:       MediaObject from video_acquisition.entrypoint.
        config:          TranscriptionConfig (env-backed, uses defaults if omitted).
        event_bus:       EventBus for progress events (UI, orchestration, WebSocket).
        session_id:      Optional session ID — propagated through pipeline for tracing.
        job_id:          Optional job ID — propagated through pipeline for orchestration.
        save_srt_file:   If True, write {video_id}.srt to TRANSCRIPT_DIR.
        save_vtt_file:   If True, write {video_id}.vtt to TRANSCRIPT_DIR.
        save_json_file:  If True, write {video_id}.json to TRANSCRIPT_DIR.

    Returns:
        TranscriptionStatus — NEVER raises. All errors are captured in .error.

    Pipeline contract:
        Check result.success before consuming result.result.
        result.result is None on failure.
    """
    video_id = getattr(media_obj, "video_id", "unknown")
    start = time.monotonic()

    config.ensure_directories()

    try:
        t = Transcriber(config=config, event_bus=event_bus)
        transcript: TranscriptResult = t.transcribe(
            media_obj=media_obj,
            session_id=session_id,
            job_id=job_id,
        )
    except TranscriptionError as exc:
        logger.error(
            f"Transcription failed: {exc}",
            extra={"video_id": video_id, "stage": "entrypoint"},
            exc_info=True,
        )
        event_bus.emit(TranscriptionFailedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            error=str(exc),
            error_type=type(exc).__name__,
            recoverable=exc.recoverable,
        ))
        return TranscriptionStatus(
            success=False,
            error=str(exc),
            error_type=type(exc).__name__,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
        )
    except Exception as exc:
        # Catch unexpected errors — never crash the caller
        logger.error(
            f"Unexpected error in transcription: {exc}",
            extra={"video_id": video_id, "stage": "entrypoint"},
            exc_info=True,
        )
        event_bus.emit(TranscriptionFailedEvent(
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
            error=str(exc),
            error_type=type(exc).__name__,
            recoverable=False,
        ))
        return TranscriptionStatus(
            success=False,
            error=f"Unexpected: {exc}",
            error_type=type(exc).__name__,
            video_id=video_id,
            session_id=session_id,
            job_id=job_id,
        )

    # ── Write output files ─────────────────────────────────────────────────────
    _write_outputs(
        transcript=transcript,
        config=config,
        save_json=save_json_file,
        save_srt=save_srt_file,
        save_vtt=save_vtt_file,
    )

    elapsed = time.monotonic() - start
    logger.info(
        f"Transcription pipeline complete in {elapsed:.2f}s",
        extra={"video_id": video_id, "stage": "entrypoint_complete"},
    )

    return TranscriptionStatus(
        success=True,
        result=transcript,
        video_id=video_id,
        session_id=session_id,
        job_id=job_id,
    )


def _write_outputs(
    transcript: TranscriptResult,
    config: TranscriptionConfig,
    save_json: bool,
    save_srt: bool,
    save_vtt: bool,
) -> None:
    """
    Write output files to TRANSCRIPT_DIR.
    All write failures are logged but never propagate — the TranscriptResult
    object is the authoritative output, not the files.
    Files are a convenience for external tools and re-processing.
    """
    base = config.TRANSCRIPT_DIR / transcript.video_id
    video_id = transcript.video_id

    if save_json:
        try:
            save_json(transcript, base.with_suffix(".json"))
        except Exception as exc:
            logger.error(
                f"Failed to write JSON transcript: {exc}",
                extra={"video_id": video_id, "stage": "output"},
            )

    if save_srt:
        try:
            save_srt(transcript, base.with_suffix(".srt"))
        except Exception as exc:
            logger.error(
                f"Failed to write SRT: {exc}",
                extra={"video_id": video_id, "stage": "output"},
            )

    if save_vtt:
        try:
            save_vtt(transcript, base.with_suffix(".vtt"))
        except Exception as exc:
            logger.error(
                f"Failed to write VTT: {exc}",
                extra={"video_id": video_id, "stage": "output"},
            )
