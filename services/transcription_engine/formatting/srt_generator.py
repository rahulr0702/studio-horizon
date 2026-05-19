"""
formatting/srt_generator.py

SRT subtitle file generation from TranscriptResult.

IMPORTANT: This module converts transcript data INTO subtitle format.
It does NOT define what a subtitle is — it consumes TranscriptSegment
objects (transcript data) and formats them as SRT cues.

TranscriptSegment → SRT cue mapping:
  - One SRT cue per segment (default)
  - Max line width enforcement (breaks long segments across two lines)
  - Deterministic cue numbering (1-indexed)
  - Proper SRT timecode format: HH:MM:SS,mmm

This output is consumed by:
  - External video players
  - Social media upload tools
  - caption_styling_engine (which may re-parse SRT for styled rendering)
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import List, Optional

from ..contracts.transcript_contracts import TranscriptResult, TranscriptSegment
from ..exceptions.transcription_errors import SRTGenerationError
from ..logging_config import get_logger
from ..utils.timestamp_utils import seconds_to_srt_timecode

logger = get_logger("formatting.srt")

# SRT spec: no hard limit on line length, but 42 chars/line is standard for video
DEFAULT_MAX_LINE_WIDTH = 42
DEFAULT_MAX_LINES_PER_CUE = 2


def segment_to_srt_cue(
    segment: TranscriptSegment,
    cue_number: int,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines: int = DEFAULT_MAX_LINES_PER_CUE,
) -> str:
    """
    Convert a single TranscriptSegment to an SRT cue block.

    SRT format:
        {cue_number}
        {start} --> {end}
        {text}
        {blank line}
    """
    start_tc = seconds_to_srt_timecode(segment.start)
    end_tc = seconds_to_srt_timecode(segment.end)

    # Wrap long text to max_lines lines
    wrapped_lines = textwrap.wrap(segment.text_normalised, width=max_line_width)
    if not wrapped_lines:
        wrapped_lines = [segment.text_normalised]

    # Truncate to max_lines to prevent very tall subtitle blocks
    display_lines = wrapped_lines[:max_lines]
    text_block = "\n".join(display_lines)

    return f"{cue_number}\n{start_tc} --> {end_tc}\n{text_block}\n"


def generate_srt(
    transcript: TranscriptResult,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines_per_cue: int = DEFAULT_MAX_LINES_PER_CUE,
) -> str:
    """
    Generate a complete SRT string from a TranscriptResult.

    Returns an empty string if the transcript has no segments.
    Raises SRTGenerationError on unexpected failure.
    """
    if not transcript.segments:
        logger.warning(
            "Generating SRT for empty transcript",
            extra={"video_id": transcript.video_id, "stage": "srt"},
        )
        return ""

    try:
        cues = []
        for i, segment in enumerate(transcript.segments, start=1):
            cue = segment_to_srt_cue(
                segment, cue_number=i,
                max_line_width=max_line_width,
                max_lines=max_lines_per_cue,
            )
            cues.append(cue)

        # SRT: cues separated by blank lines, file ends with blank line
        return "\n".join(cues)

    except Exception as exc:
        raise SRTGenerationError(
            f"SRT generation failed for {transcript.video_id}: {exc}"
        ) from exc


def save_srt(
    transcript: TranscriptResult,
    output_path: Path,
    max_line_width: int = DEFAULT_MAX_LINE_WIDTH,
    max_lines_per_cue: int = DEFAULT_MAX_LINES_PER_CUE,
) -> Path:
    """
    Generate and write SRT file to disk.

    Returns the output_path on success.
    Raises SRTGenerationError or TranscriptStorageError on failure.
    """
    from ..exceptions.transcription_errors import TranscriptStorageError

    srt_content = generate_srt(transcript, max_line_width, max_lines_per_cue)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        output_path.write_text(srt_content, encoding="utf-8")
    except OSError as exc:
        raise TranscriptStorageError(
            f"Could not write SRT file to {output_path}: {exc}"
        ) from exc

    logger.info(
        f"SRT saved: {output_path.name} ({len(transcript.segments)} cues)",
        extra={"video_id": transcript.video_id, "stage": "srt"},
    )
    return output_path
