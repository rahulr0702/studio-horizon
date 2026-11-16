"""The clips a creator receives must not repeat the same moment.

Seen on a real music video: two of five delivered clips both started at
188.46 s (one 14.8 s, one 43.5 s long).
"""

from orchestration.tasks.clip_detection import _prepare_production_clips
from services.clip_detection_engine.contracts.clip_contracts import ClipCandidate, make_clip_id


def _clip(start, end, score):
    return ClipCandidate(
        clip_id=make_clip_id("vid", start, end), video_id="vid",
        start_time=start, end_time=end, transcript_excerpt="x", engagement_score=score,
    )


def test_overlapping_alternatives_collapse_to_the_best_one():
    clips = [_clip(188.46, 203.22, 0.6), _clip(188.46, 231.96, 0.5), _clip(71.5, 85.9, 0.55), _clip(200.0, 240.0, 0.4)]

    chosen, _, note = _prepare_production_clips(
        clips, requested_clips=5, direction="", used_fallback=False,
        selection_source="legacy", v2_failure=None,
    )

    assert [(c.start_time, c.end_time) for c in chosen] == [(188.46, 203.22), (71.5, 85.9), (200.0, 240.0)]
    assert note and "Only 3" in note  # fewer clips is said plainly, not padded


def test_adjacent_clips_are_both_kept():
    chosen, _, _ = _prepare_production_clips(
        [_clip(0.0, 20.0, 0.6), _clip(19.0, 40.0, 0.5)], requested_clips=5, direction="",
        used_fallback=False, selection_source="legacy", v2_failure=None,
    )
    assert len(chosen) == 2
