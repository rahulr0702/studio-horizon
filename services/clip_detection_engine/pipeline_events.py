"""
pipeline_events.py

Structured progress event system for clip_detection_engine.

Event lifecycle:
  clip_detection_started → scoring_progress (×N) → segmentation_progress (×N)
  → ranking_complete → clip_detection_completed | clip_detection_failed
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field


class EventType(str, Enum):
    CLIP_DETECTION_STARTED = "clip_detection_started"
    SCORING_PROGRESS = "scoring_progress"
    SEGMENTATION_PROGRESS = "segmentation_progress"
    RANKING_COMPLETE = "ranking_complete"
    CLIP_DETECTION_COMPLETED = "clip_detection_completed"
    CLIP_DETECTION_FAILED = "clip_detection_failed"


class PipelineEvent(BaseModel):
    event_type: EventType
    video_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    payload: Dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")


class ClipDetectionStartedEvent(PipelineEvent):
    event_type: EventType = EventType.CLIP_DETECTION_STARTED
    segment_count: int
    duration_seconds: float


class ScoringProgressEvent(PipelineEvent):
    event_type: EventType = EventType.SCORING_PROGRESS
    progress: float = Field(..., ge=0.0, le=1.0)
    segments_scored: int
    total_segments: int


class SegmentationProgressEvent(PipelineEvent):
    event_type: EventType = EventType.SEGMENTATION_PROGRESS
    clips_formed: int


class RankingCompleteEvent(PipelineEvent):
    event_type: EventType = EventType.RANKING_COMPLETE
    total_clips: int
    top_score: float


class ClipDetectionCompletedEvent(PipelineEvent):
    event_type: EventType = EventType.CLIP_DETECTION_COMPLETED
    clip_count: int
    total_duration_seconds: float
    top_engagement_score: float
    detection_duration_seconds: float


class ClipDetectionFailedEvent(PipelineEvent):
    event_type: EventType = EventType.CLIP_DETECTION_FAILED
    error: str
    error_type: str
    recoverable: bool


EventHandler = Callable[[PipelineEvent], None]


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handlers: Dict[EventType, List[EventHandler]] = {}

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        with self._lock:
            self._handlers.setdefault(event_type, []).append(handler)

    def subscribe_all(self, handler: EventHandler) -> None:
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
        with self._lock:
            handlers = list(self._handlers.get(event.event_type, []))
        for handler in handlers:
            try:
                handler(event)
            except Exception as exc:
                import logging
                logging.getLogger("studiohorizon.clip_detection_engine.events").error(
                    f"EventBus handler raised: {exc}", exc_info=True
                )

    def clear(self) -> None:
        with self._lock:
            self._handlers.clear()


default_bus = EventBus()
