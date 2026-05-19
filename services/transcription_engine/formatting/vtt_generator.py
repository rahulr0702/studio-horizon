"""
formatting/vtt_generator.py

WebVTT subtitle generation from TranscriptResult.

WebVTT differences from SRT:
  - Header line: "WEBVTT"
  - Timecode separator: '.' not ','  (HH:MM:SS.mmm)
  - Optional cue IDs
  - Supports styling metadata (not used here — pure content only)

Consumed by:
  - Web-based video players (HTML5 <track> element)
  - HLS streaming pipelines
  - caption_styling_engine for web exports
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from ..contracts.transcript_contracts import TranscriptResult, TranscriptSegment
from ..exceptions.transcription_errors import VTTGenerationError
from ..logging_config import get_logger
from ..utils.timestamp_utils import seconds_to_vtt_timecode

logger = get_logger("formatting.vtt")

DEFAULT_MAX_LINE_WIDTH = 42
DEFAULT_MAX_LINES_PER_CUE = 2


def segment_to_vtt_cue(
    segment: TranscriptSegment,
    cue_id: int,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines: int = DEFAULT_MAX_LINES_PER_CUE,
) -> str:
    """Convert a TranscriptSegment to a WebVTT cue block."""
    start_tc = seconds_to_vtt_timecode(segment.start)
    end_tc = seconds_to_vtt_timecode(segment.end)

    wrapped = textwrap.wrap(segment.text_normalised, width=max_line_width)
    if not wrapped:
        wrapped = [segment.text_normalised]
    display_lines = wrapped[:max_lines]
    text_block = "\n".join(display_lines)

    # VTT cue: optional ID line, then timing, then text
    return f"{cue_id}\n{start_tc} --> {end_tc}\n{text_block}\n"


def generate_vtt(
    transcript: TranscriptResult,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines_per_cue: int = DEFAULT_MAX_LINES_PER_CUE,
) -> str:
    """
    Generate a complete WebVTT string from a TranscriptResult.
    Returns a minimal valid VTT (header only) for empty transcripts.
    """
    header = "WEBVTT\n\n"

    if not transcript.segments:
        return header

    try:
        cues = []
        for i, segment in enumerate(transcript.segments, start=1):
            cue = segment_to_vtt_cue(
                segment, cue_id=i,
                max_line_width=max_line_width,
                max_lines=max_lines_per_cue,
            )
            cues.append(cue)

        return header + "\n".join(cues)

    except Exception as exc:
        raise VTTGenerationError(
            f"VTT generation failed for {transcript.video_id}: {exc}"
        ) from exc


def save_vtt(
    transcript: TranscriptResult,
    output_path: Path,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines_per_cue: int = DEFAULT_MAX_LINES_PER_CUE,
) -> Path:
    from ..exceptions.transcription_errors import TranscriptStorageError

    vtt_content = generate_vtt(transcript, max_line_width, max_lines_per_cue)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        output_path.write_text(vtt_content, encoding="utf-8")
    except OSError as exc:
        raise TranscriptStorageError(f"Could not write VTT file to {output_path}: {exc}") from exc

    logger.info(
        f"VTT saved: {output_path.name} ({len(transcript.segments)} cues)",
        extra={"video_id": transcript.video_id, "stage": "vtt"},
    )
    return output_path
