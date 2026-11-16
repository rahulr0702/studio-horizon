"""
contracts/transcript_contracts.py

Canonical output contract for transcription_engine.

Key design decisions:
1. DETERMINISTIC IDs — segment_id and transcript_id are sha256-derived from
   (video_id, position). Repeated runs on the same input produce identical IDs.
   This is non-negotiable for clip_detection_engine and subtitle_engine
   which cross-reference segments across pipeline stages.

2. TRANSCRIPT != SUBTITLE — TranscriptSegment carries raw timing and text.
   SRT/VTT cue formatting is the subtitle_engine's job, not ours.

3. SCHEMA VERSIONING — schema_version field enables downstream modules to
   detect breaking changes without failing silently.

4. PIPELINE SELF-SUFFICIENCY — TranscriptResult carries enough context
   (video_id, title, duration) that downstream modules can operate without
   re-fetching the MediaObject.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


SCHEMA_VERSION = "1.0"


class TranscriptWord(BaseModel):
    """Single word with precise timing. Used by subtitle_engine for karaoke highlighting."""
    word: str
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def end_after_start(self) -> "TranscriptWord":
        if self.end < self.start:
            raise ValueError(f"Word '{self.word}': end ({self.end}) < start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def normalised(self) -> str:
        """Lowercased stripped form — for keyword matching."""
        return self.word.strip().lower()


class TranscriptSegment(BaseModel):
    """
    A contiguous phrase or sentence.
    Primary unit consumed by subtitle_engine, clip_detection_engine, analytics_engine.
    """
    segment_id: str          # deterministic — sha256(video_id + index)[:16]
    index: int = Field(..., ge=0)
    start: float = Field(..., ge=0.0)
    end: float = Field(..., ge=0.0)
    text: str
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    words: List[TranscriptWord] = Field(default_factory=list)
    language: Optional[str] = None  # per-segment (future multilingual)

    @model_validator(mode="after")
    def validate_timing(self) -> "TranscriptSegment":
        if self.end < self.start:
            raise ValueError(f"Segment {self.index}: end ({self.end}) < start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def word_count(self) -> int:
        return len(self.words) if self.words else len(self.text.split())

    @property
    def words_per_second(self) -> float:
        if self.duration <= 0:
            return 0.0
        return self.word_count / self.duration

    @property
    def text_normalised(self) -> str:
        """Whitespace-collapsed, stripped — for downstream text analysis."""
        return " ".join(self.text.split())


class TranscriptResult(BaseModel):
    """
    Full transcript produced by transcription_engine.
    The ONLY object downstream modules should import from this module.
    """
    transcript_id: str            # deterministic: sha256(video_id + model_name)[:32]
    schema_version: str = Field(default=SCHEMA_VERSION)

    # Provenance
    video_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None

    # Context (self-sufficient for downstream modules)
    source_url: Optional[str] = None
    title: Optional[str] = None
    duration_seconds: float = Field(..., gt=0)

    # Transcription metadata
    language: str = "unknown"
    language_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    model_name: str
    compute_type: str = "int8"

    # Content
    segments: List[TranscriptSegment] = Field(default_factory=list)

    # Lifecycle
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    transcription_duration_seconds: Optional[float] = None  # wall-clock
    was_empty: bool = False   # True if silent/no speech detected
    # How speech was found and what the audio most likely contains. Heuristic
    # from Silero VAD + Whisper output, not a trained audio classifier.
    # Keys: classification, method, vad_speech_coverage, final_speech_coverage,
    # retried_without_vad, annotations. None for transcripts made before this.
    speech_detection: Optional[Dict[str, Any]] = None

    @property
    def full_text(self) -> str:
        return " ".join(seg.text_normalised for seg in self.segments)

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def all_words(self) -> List[TranscriptWord]:
        words = []
        for seg in self.segments:
            words.extend(seg.words)
        return words

    @property
    def word_count(self) -> int:
        return sum(seg.word_count for seg in self.segments)

    def get_segment_at(self, timestamp: float) -> Optional[TranscriptSegment]:
        """Return the segment active at the given timestamp, or None."""
        for seg in self.segments:
            if seg.start <= timestamp <= seg.end:
                return seg
        return None

    def to_pipeline_dict(self) -> dict:
        """JSON-serialisable dict for IPC, queues, and pipeline handoff."""
        return self.model_dump(mode="json")

    class Config:
        use_enum_values = True


class TranscriptionStatus(BaseModel):
    """
    Returned by the entrypoint for both success and failure.
    Downstream modules check .success before consuming .result.
    """
    success: bool
    result: Optional[TranscriptResult] = None
    error: Optional[str] = None
    error_type: Optional[str] = None    # exception class name for monitoring
    video_id: str
    session_id: Optional[str] = None
    job_id: Optional[str] = None


# ── Deterministic ID helpers ───────────────────────────────────────────────────

def make_transcript_id(video_id: str, model_name: str) -> str:
    """Same video + model always produces the same transcript_id."""
    key = f"{video_id}:{model_name}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def make_segment_id(video_id: str, segment_index: int) -> str:
    """Same video + position always produces the same segment_id."""
    key = f"{video_id}:seg:{segment_index:06d}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]
