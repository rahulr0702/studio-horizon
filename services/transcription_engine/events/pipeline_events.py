"""
events/pipeline_events.py

Structured progress event system for transcription_engine.

Design:
- Events are pure data objects (Pydantic) — no I/O, no side effects.
- EventBus is a lightweight pub/sub registry that calls registered handlers
  synchronously. It is NOT a message broker.
- Future compatibility: handlers can be swapped to emit over WebSockets,
  write to a Redis stream, or push to a job queue with zero changes to
  the transcription core.
- Thread-safety: handler registry uses a lock. Event dispatch does not —
  handlers are expected to be fast (logging, state updates). Long-running
  handlers should enqueue work asynchronously.

Event lifecycle:
  transcription_started → model_loaded → segment_processed (×N)
  → transcription_completed | transcription_failed
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field


class EventType(str, Enum):
    TRANSCRIPTION_STARTED = "transcription_started"
    MODEL_LOADED = "model_loaded"
    MODEL_REUSED = "model_reused"
    SEGMENT_PROCESSED = "segment_processed"
    TRANSCRIPTION_COMPLETED = "transcription_completed"
    TRANSCRIPTION_FAILED = "transcription_failed"
    EMPTY_AUDIO_DETECTED = "empty_audio_detected"


class PipelineEvent(BaseModel):
    """Base event. All events carry video_id and a timestamp."""
    event_type: EventType
    video_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    # Flexible payload — subclasses add typed fields; this dict handles extras
    payload: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict:
        """JSON-safe dict for WebSocket/queue emission."""
        return self.model_dump(mode="json")


class TranscriptionStartedEvent(PipelineEvent):
    event_type: EventType = EventType.TRANSCRIPTION_STARTED
    audio_path: str
    duration_seconds: float
    model_name: str


class ModelLoadedEvent(PipelineEvent):
    event_type: EventType = EventType.MODEL_LOADED
    model_name: str
    device: str
    compute_type: str
    load_duration_seconds: float


class ModelReusedEvent(PipelineEvent):
    event_type: EventType = EventType.MODEL_REUSED
    model_name: str


class SegmentProcessedEvent(PipelineEvent):
    event_type: EventType = EventType.SEGMENT_PROCESSED
    segment_index: int
    segment_start: float
    segment_end: float
    segments_so_far: int
    # Progress [0.0, 1.0] — based on timestamp position vs total duration
    progress: float = Field(..., ge=0.0, le=1.0)


class TranscriptionCompletedEvent(PipelineEvent):
    event_type: EventType = EventType.TRANSCRIPTION_COMPLETED
    transcript_id: str
    segment_count: int
    word_count: int
    language: str
    duration_seconds: float
    transcription_duration_seconds: float


class TranscriptionFailedEvent(PipelineEvent):
    event_type: EventType = EventType.TRANSCRIPTION_FAILED
    error: str
    error_type: str
    recoverable: bool


class EmptyAudioDetectedEvent(PipelineEvent):
    event_type: EventType = EventType.EMPTY_AUDIO_DETECTED
    audio_path: str


# ── EventBus ───────────────────────────────────────────────────────────────────

EventHandler = Callable[[PipelineEvent], None]


class EventBus:
    """
    Lightweight synchronous pub/sub event bus.

    Thread-safe registration. Dispatch is synchronous — handlers should be fast.

    Usage:
        bus = EventBus()
        bus.subscribe(EventType.SEGMENT_PROCESSED, my_handler)
        bus.emit(SegmentProcessedEvent(...))

    Future WebSocket upgrade:
        Replace handler body with: asyncio.create_task(ws.send(event.to_dict()))
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handlers: Dict[EventType, List[EventHandler]] = {}

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        with self._lock:
            self._handlers.setdefault(event_type, []).append(handler)

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe to every event type."""
        for et in EventType:
            self.subscribe(et, handler)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        with self._lock:
            handlers = self._handlers.get(event_type, [])
            try:
                handlers.remove(handler)
            except ValueError:
                pass

    def emit(self, event: PipelineEvent) -> None:
        """
        Dispatch event to all registered handlers.
        Exceptions in handlers are caught and logged — they must NOT crash the pipeline.
        """
        with self._lock:
            handlers = list(self._handlers.get(event.event_type, []))

        for handler in handlers:
            try:
                handler(event)
            except Exception as exc:
                # Handlers must never break the pipeline
                import logging
                logging.getLogger("studiohorizon.transcription_engine.events").error(
                    f"EventBus handler raised: {exc}", exc_info=True
                )

    def clear(self) -> None:
        with self._lock:
            self._handlers.clear()


# Module-level default bus — shared within a process
default_bus = EventBus()
