"""Measure where the production (legacy) detector puts clip boundaries.

Runs ClipGenerator + ClipRanker exactly as detect_clips does, takes the top N
by score (as the clip_detection task does) and checks every edge against the
transcript's own word and sentence timings. Objective checks only: it says
nothing about whether a clip is interesting.

    python -m services.benchmark.clip_boundaries <transcript.json> [...] [--top 5]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from services.clip_detection_engine.config import ClipDetectionConfig
from services.clip_detection_engine.ranking.clip_ranker import ClipRanker
from services.clip_detection_engine.segmentation.clip_generator import ClipGenerator
from services.transcription_engine.contracts.transcript_contracts import (
    TranscriptResult,
    TranscriptSegment,
)

_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")
# An edge this close to a sentence edge (plus clip padding) counts as on it.
_TOLERANCE = 0.8


def load_transcript(path: Path) -> TranscriptResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    segments = data.pop("segments", [])
    result = TranscriptResult(**data)
    result.segments = [TranscriptSegment(**s) for s in segments]
    return result


def measure(transcript: TranscriptResult, top_n: int = 5) -> dict[str, Any]:
    words = [w for s in transcript.segments for w in s.words]
    starts = [words[0].start] if words else []
    starts += [words[i].start for i in range(1, len(words)) if _SENTENCE_END.search(words[i - 1].word.strip())]
    ends = [w.end for w in words if _SENTENCE_END.search(w.word.strip())]
    has_sentences = len(ends) >= 2

    config = ClipDetectionConfig()
    generator = ClipGenerator(config)
    pool = generator.generate(transcript, transcript.video_id)
    timings = [(s.start, s.end) for s in transcript.segments]
    _, meta = generator.scorer.score_segments_with_metadata(
        timings, [s.words_per_second for s in transcript.segments],
        [s.text_normalised for s in transcript.segments],
    )
    ranked = ClipRanker(config).rank(pool, segment_metadata=meta) if pool else []
    top = sorted(ranked, key=lambda c: c.engagement_score, reverse=True)[:top_n]

    def midword(t: float) -> bool:
        return any(w.start + 0.05 < t < w.end - 0.05 for w in words)

    clips = []
    for c in top:
        clips.append({
            "start": round(c.start_time, 2),
            "end": round(c.end_time, 2),
            "duration": round(c.duration, 1),
            "start_on_sentence": any(p - _TOLERANCE <= c.start_time <= p + 0.15 for p in starts) if has_sentences else None,
            "end_on_sentence": any(p - 0.15 <= c.end_time <= p + _TOLERANCE for p in ends) if has_sentences else None,
            "start_midword": midword(c.start_time),
            "end_midword": midword(c.end_time),
            "reasons": c.reasons,
            "excerpt": c.transcript_excerpt[:160],
        })

    def count(key: str) -> int | None:
        values = [clip[key] for clip in clips]
        return None if any(v is None for v in values) else sum(values)

    return {
        "video_id": transcript.video_id,
        "source_seconds": round(transcript.duration_seconds, 1),
        "segments": len(transcript.segments),
        "words": len(words),
        "sentences": len(ends),
        "speech_detection": transcript.speech_detection,
        "pool": len(pool),
        "selected": len(clips),
        "durations": [clip["duration"] for clip in clips],
        "start_on_sentence": count("start_on_sentence"),
        "end_on_sentence": count("end_on_sentence"),
        "midword_cuts": sum(clip["start_midword"] + clip["end_midword"] for clip in clips),
        "clips": clips,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("transcripts", nargs="+", type=Path)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args(argv)
    print(json.dumps([measure(load_transcript(p), args.top) for p in args.transcripts], indent=2))


if __name__ == "__main__":
    main()
