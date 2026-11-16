"""Genuine visual structure extraction for the Video Intelligence Graph.

The extractor streams decoded frames with PyAV, samples frames using their
presentation timestamps, and measures normalized luma and histogram change.
Scene cuts are transparent candidates from abrupt frame differences. Fades,
dissolves, wipes, object recognition, and semantic scene understanding are
not produced by this module.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional

import numpy as np

from ..models import FrameObservation, SceneCut, SegmentStructure, StructureLayer
from .errors import AnalysisFailed

logger = logging.getLogger(__name__)

SAMPLE_FPS = 2.0
MAX_SAMPLED_FRAMES = 1_800
SAMPLE_WIDTH = 64
SAMPLE_HEIGHT = 36
SCENE_CUT_THRESHOLD = 0.25
MIN_CUT_GAP_SECONDS = 1.0
HISTOGRAM_BINS = 32

ANALYSIS_METHOD = (
    "pyav_streaming_decode + numpy_luma_histogram_difference"
)

_BASE_LIMITATIONS = [
    "Scene cuts are candidates from abrupt luma/histogram changes. Fades, "
    "dissolves, wipes, camera motion, and semantic scene changes are not "
    "classified.",
    "No object, face, action, or text recognition is performed on sampled "
    "frames.",
    "Frame rate is the container-reported average; timestamps come from "
    "decoded presentation timestamps, so variable frame rate is handled "
    "without assuming index / fps.",
]


def extract_visual_structure(
    media_path: str | Path,
    *,
    duration_hint: Optional[float] = None,
    sample_fps: float = SAMPLE_FPS,
    max_frames: int = MAX_SAMPLED_FRAMES,
    scene_cut_threshold: float = SCENE_CUT_THRESHOLD,
    min_cut_gap_seconds: float = MIN_CUT_GAP_SECONDS,
) -> StructureLayer:
    """Extract timestamped frame observations and scene-cut candidates.

    Ordinary media problems are returned as an explicit ``StructureLayer``
    with ``analysis_status`` set to ``unavailable`` or ``failed``. A partial
    decode returns the observations that were genuinely measured and records
    the error, rather than fabricating missing frames.
    """
    path = Path(media_path)
    limitations = list(_BASE_LIMITATIONS)
    structure = StructureLayer(
        analysis_method=ANALYSIS_METHOD,
        analysis_status="failed",
        analysis_limitations=limitations,
    )

    if not path.is_file():
        structure.analysis_status = "unavailable"
        structure.analysis_error = f"Media file not found: {path}"
        return structure

    if path.stat().st_size == 0:
        structure.analysis_status = "failed"
        structure.analysis_error = f"Media file is empty: {path}"
        return structure

    try:
        import av
    except ImportError:  # pragma: no cover - dependency is declared
        structure.analysis_status = "unavailable"
        structure.analysis_error = (
            "PyAV is not installed; visual decoding is unavailable."
        )
        return structure

    if sample_fps <= 0.0:
        structure.analysis_status = "failed"
        structure.analysis_error = "sample_fps must be greater than zero."
        return structure
    if max_frames <= 0:
        structure.analysis_status = "failed"
        structure.analysis_error = "max_frames must be greater than zero."
        return structure

    observations: list[FrameObservation] = []
    score_rows: list[tuple[float, float]] = []
    duration: Optional[float] = None
    estimated_duration = False
    frame_rate: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    sample_interval = 1.0 / sample_fps
    truncated = False
    skipped_without_timestamp = 0
    negative_timestamps = 0
    decode_error: Optional[Exception] = None

    try:
        with av.open(
            str(path),
            mode="r",
            metadata_errors="ignore",
        ) as container:
            if not container.streams.video:
                structure.analysis_status = "unavailable"
                structure.analysis_error = "No decodable video stream was found."
                return structure

            stream = container.streams.video[0]
            duration = _container_duration(container, stream, av)
            if duration is not None and duration <= 0.0:
                duration = None
            if duration is None and duration_hint is not None:
                if duration_hint > 0.0:
                    duration = float(duration_hint)
                    estimated_duration = True
                    limitations.append(
                        "Container duration was unavailable; job metadata "
                        "duration was used for segment bounds."
                    )
            elif (
                duration is not None
                and duration_hint is not None
                and duration_hint > 0.0
                and abs(duration - float(duration_hint))
                > max(1.0, duration_hint * 0.1)
            ):
                limitations.append(
                    "Decoded container duration differs from job metadata "
                    f"({duration:.3f}s vs {float(duration_hint):.3f}s); "
                    "decoded container duration was used."
                )

            frame_rate = _stream_frame_rate(stream)
            width = int(stream.codec_context.width or 0) or None
            height = int(stream.codec_context.height or 0) or None
            origin = _stream_origin(stream)

            if duration is not None and duration > 0.0:
                sample_interval = max(1.0 / sample_fps, duration / max_frames)

            next_target = 0.0
            last_time = -1.0
            previous_gray: Optional[np.ndarray] = None
            previous_histogram: Optional[np.ndarray] = None

            try:
                for frame in container.decode(stream):
                    timestamp = _frame_time_seconds(frame, stream, origin)
                    if timestamp is None:
                        skipped_without_timestamp += 1
                        continue
                    if timestamp < 0.0:
                        negative_timestamps += 1
                        timestamp = 0.0
                    if duration is not None and timestamp > duration + 0.5:
                        # Ignore trailing frames whose timestamps lie beyond
                        # the declared media duration.
                        continue
                    if duration is not None:
                        timestamp = min(timestamp, duration)
                    if timestamp + 1e-6 < next_target:
                        continue
                    if timestamp <= last_time + 1e-9:
                        continue

                    gray = _sample_gray(frame)
                    luma_mean = float(np.mean(gray)) / 255.0
                    luma_std = float(np.std(gray)) / 255.0
                    luma_difference = None
                    histogram_distance = None
                    change_score = None

                    histogram = _luma_histogram(gray)
                    if previous_gray is not None and previous_histogram is not None:
                        luma_difference = float(
                            np.mean(
                                np.abs(
                                    gray.astype(np.int16)
                                    - previous_gray.astype(np.int16)
                                )
                            )
                        ) / 255.0
                        histogram_distance = float(
                            0.5
                            * np.abs(histogram - previous_histogram).sum()
                        )
                        change_score = 0.5 * (
                            _clamp01(luma_difference)
                            + _clamp01(histogram_distance)
                        )
                        score_rows.append((timestamp, _clamp01(change_score)))

                    observations.append(
                        FrameObservation(
                            time=round(timestamp, 6),
                            luma_mean=round(_clamp01(luma_mean), 6),
                            luma_std=round(_clamp01(luma_std), 6),
                            luma_difference=(
                                round(_clamp01(luma_difference), 6)
                                if luma_difference is not None
                                else None
                            ),
                            histogram_distance=(
                                round(_clamp01(histogram_distance), 6)
                                if histogram_distance is not None
                                else None
                            ),
                            change_score=(
                                round(_clamp01(change_score), 6)
                                if change_score is not None
                                else None
                            ),
                        )
                    )
                    previous_gray = gray
                    previous_histogram = histogram
                    last_time = timestamp
                    next_target = timestamp + sample_interval

                    if len(observations) >= max_frames:
                        truncated = True
                        break
            except Exception as exc:  # decode error after zero or more frames
                decode_error = exc

    except Exception as exc:
        structure.analysis_status = "failed"
        structure.analysis_error = f"Video container could not be opened: {exc}"
        return structure

    if not observations:
        structure.analysis_status = "failed"
        if decode_error is not None:
            structure.analysis_error = f"Video decode failed: {decode_error}"
        else:
            structure.analysis_error = "No video frames could be decoded."
        structure.analysis_limitations = limitations
        return structure

    if duration is None:
        duration = max(0.0, observations[-1].time + sample_interval)
        estimated_duration = True
        limitations.append(
            "Container duration was unavailable; duration was estimated from "
            "the last sampled frame timestamp plus one sampling interval."
        )

    cuts = _detect_scene_cuts(
        score_rows,
        duration=duration,
        threshold=scene_cut_threshold,
        min_gap_seconds=min_cut_gap_seconds,
    )
    segments = _build_segments(duration, cuts)

    if truncated:
        limitations.append(
            f"Sampling cap reached at {max_frames} frames; later video was "
            "not analyzed."
        )
    if skipped_without_timestamp:
        limitations.append(
            f"{skipped_without_timestamp} decoded frame(s) had no usable "
            "presentation timestamp and were skipped."
        )
    if negative_timestamps:
        limitations.append(
            f"{negative_timestamps} decoded frame timestamp(s) were negative "
            "after start-time normalization and were clamped to zero."
        )
    if width is None or height is None:
        limitations.append(
            "Source frame dimensions were not reported by the container."
        )
    if frame_rate is None:
        limitations.append(
            "Container-reported frame rate was unavailable; decoded "
            "presentation timestamps were still used."
        )
    if decode_error is not None:
        limitations.append(f"Decode stopped early: {decode_error}")

    structure.video_duration_seconds = round(duration, 6)
    structure.frame_rate = frame_rate
    structure.width = width
    structure.height = height
    structure.sampled_frame_count = len(observations)
    structure.sample_interval_seconds = round(sample_interval, 6)
    structure.frames = observations
    structure.segments = segments
    structure.total_scene_cuts = len(cuts)
    structure.total_segments = len(segments)
    structure.analysis_limitations = limitations

    if (
        decode_error is not None
        or truncated
        or skipped_without_timestamp
        or negative_timestamps
        or estimated_duration
        or width is None
        or height is None
        or frame_rate is None
    ):
        structure.analysis_status = "partial"
    else:
        structure.analysis_status = "completed"

    if decode_error is not None:
        structure.analysis_error = f"Video decode stopped early: {decode_error}"

    return structure


def _container_duration(container: object, stream: object, av_module: object) -> Optional[float]:
    duration = getattr(container, "duration", None)
    if duration is not None:
        try:
            return float(duration) / float(getattr(av_module, "time_base"))
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    stream_duration = getattr(stream, "duration", None)
    time_base = getattr(stream, "time_base", None)
    if stream_duration is not None and time_base is not None:
        try:
            return float(stream_duration * time_base)
        except (TypeError, ValueError):
            return None
    return None


def _stream_frame_rate(stream: object) -> Optional[float]:
    for attribute in ("average_rate", "guessed_rate", "base_rate"):
        rate = getattr(stream, attribute, None)
        if rate is None:
            continue
        try:
            value = float(rate)
        except (TypeError, ValueError, ZeroDivisionError):
            continue
        if math.isfinite(value) and value > 0.0:
            return round(value, 6)
    return None


def _stream_origin(stream: object) -> float:
    start_time = getattr(stream, "start_time", None)
    time_base = getattr(stream, "time_base", None)
    if start_time is None or time_base is None:
        return 0.0
    try:
        return float(start_time * time_base)
    except (TypeError, ValueError):
        return 0.0


def _frame_time_seconds(
    frame: object,
    stream: object,
    origin: float,
) -> Optional[float]:
    # ``frame.time`` already applies the frame's own time base, which is more
    # robust than assuming it matches the stream time base. Fall back to the
    # raw PTS only if the property is unavailable.
    frame_time = getattr(frame, "time", None)
    if frame_time is not None:
        try:
            return float(frame_time) - origin
        except (TypeError, ValueError):
            pass
    pts = getattr(frame, "pts", None)
    time_base = getattr(stream, "time_base", None)
    if pts is not None and time_base is not None:
        try:
            return float(pts * time_base) - origin
        except (TypeError, ValueError):
            return None
    return None


def _sample_gray(frame: object) -> np.ndarray:
    sampled = frame.reformat(
        width=SAMPLE_WIDTH,
        height=SAMPLE_HEIGHT,
        format="gray",
    )
    array = np.asarray(sampled.to_ndarray())
    if array.ndim == 3:
        array = array[..., 0]
    if array.shape != (SAMPLE_HEIGHT, SAMPLE_WIDTH):
        raise AnalysisFailed(
            "Sampled frame has unexpected shape "
            f"{array.shape}; expected {(SAMPLE_HEIGHT, SAMPLE_WIDTH)}."
        )
    return np.clip(array, 0, 255).astype(np.uint8)


def _luma_histogram(gray: np.ndarray) -> np.ndarray:
    counts = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    bins = counts.reshape(HISTOGRAM_BINS, 256 // HISTOGRAM_BINS).sum(axis=1)
    total = bins.sum()
    if total <= 0.0:
        return np.zeros(HISTOGRAM_BINS, dtype=np.float64)
    return bins / total


def _detect_scene_cuts(
    score_rows: list[tuple[float, float]],
    *,
    duration: float,
    threshold: float,
    min_gap_seconds: float,
) -> list[SceneCut]:
    cuts: list[SceneCut] = []
    if not score_rows:
        return cuts

    for index, (timestamp, score) in enumerate(score_rows):
        if not math.isfinite(score) or score < threshold:
            continue
        if timestamp <= 0.0 or timestamp >= duration - 1e-6:
            continue
        previous_score = score_rows[index - 1][1] if index > 0 else -1.0
        next_score = (
            score_rows[index + 1][1]
            if index + 1 < len(score_rows)
            else -1.0
        )
        if score + 1e-9 < previous_score or score + 1e-9 < next_score:
            continue

        candidate = SceneCut(
            time=round(timestamp, 6),
            cut_type="hard",
            confidence=round(_clamp01(score), 6),
            source="frame_difference",
        )
        if cuts and candidate.time - cuts[-1].time < min_gap_seconds:
            if candidate.confidence > cuts[-1].confidence:
                cuts[-1] = candidate
            continue
        cuts.append(candidate)

    return cuts


def _build_segments(
    duration: float,
    cuts: list[SceneCut],
) -> list[SegmentStructure]:
    if duration <= 0.0:
        return []

    boundaries = [0.0]
    boundaries.extend(
        cut.time for cut in cuts if 0.0 < cut.time < duration
    )
    boundaries.append(duration)
    boundaries = sorted(set(round(value, 6) for value in boundaries))

    segments: list[SegmentStructure] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end - start <= 1e-6:
            continue
        cuts_at_start = [
            cut for cut in cuts if abs(cut.time - start) <= 1e-6
        ]
        confidence = (
            min(cut.confidence for cut in cuts_at_start)
            if cuts_at_start
            else 1.0
        )
        segments.append(
            SegmentStructure(
                segment_index=len(segments),
                start=round(start, 6),
                end=round(end, 6),
                segment_type="scene",
                scene_cuts=cuts_at_start,
                confidence=round(confidence, 6),
            )
        )
    return segments


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
