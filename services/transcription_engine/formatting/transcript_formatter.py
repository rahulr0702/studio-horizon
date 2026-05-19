"""
formatting/transcript_formatter.py

JSON transcript serialisation and normalisation.

Produces the canonical JSON transcript file — separate from SRT/VTT.
This JSON is the primary interchange format between pipeline modules.

Downstream consumers:
  - clip_detection_engine (reads segments + word timestamps + confidence)
  - analytics_engine (full text, language, segment density)
  - future AI enhancement layers (full structured data)

NOT consumed directly by subtitle_engine — that module reads TranscriptResult
objects from the pipeline, not from disk.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..contracts.transcript_contracts import TranscriptResult
from ..exceptions.transcription_errors import TranscriptFormattingError, TranscriptStorageError
from ..logging_config import get_logger

logger = get_logger("formatting.transcript")


def to_json_string(transcript: TranscriptResult, indent: int = 2) -> str:
    """
    Serialise TranscriptResult to a formatted JSON string.
    All fields included — downstream modules can cherry-pick what they need.
    """
    try:
        data = transcript.to_pipeline_dict()
        return json.dumps(data, indent=indent, ensure_ascii=False)
    except Exception as exc:
        raise TranscriptFormattingError(
            f"JSON serialisation failed for {transcript.video_id}: {exc}"
        ) from exc


def save_json(transcript: TranscriptResult, output_path: Path, indent: int = 2) -> Path:
    """Write transcript JSON to disk. Returns output_path."""
    json_str = to_json_string(transcript, indent)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        output_path.write_text(json_str, encoding="utf-8")
    except OSError as exc:
        raise TranscriptStorageError(
            f"Could not write JSON transcript to {output_path}: {exc}"
        ) from exc

    logger.info(
        f"Transcript JSON saved: {output_path.name} "
        f"({transcript.segment_count} segments, {transcript.word_count} words)",
        extra={"video_id": transcript.video_id, "stage": "json_export"},
    )
    return output_path


def load_json(json_path: Path) -> TranscriptResult:
    """
    Load a TranscriptResult from a JSON file.
    Useful for re-processing without re-transcribing.
    Raises TranscriptFormattingError on invalid schema.
    """
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        return TranscriptResult.model_validate(data)
    except Exception as exc:
        raise TranscriptFormattingError(
            f"Could not load transcript from {json_path}: {exc}"
        ) from exc
