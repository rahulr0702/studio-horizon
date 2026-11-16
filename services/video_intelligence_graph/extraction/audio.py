"""Genuine audio signal extraction for the Video Intelligence Graph.

Only signals that can be measured with the installed dependencies are
produced:

* duration from decoded samples;
* short-time RMS energy in dBFS;
* speech intervals from faster-whisper's bundled Silero VAD v6 ONNX model;
* low-energy non-speech intervals, explicitly labelled as an energy
  observation rather than a semantic audio-event classifier.

Pitch, speaking rate, music/laughter/applause classification, and emotion
labels are intentionally absent. They require estimators/classifiers that are
not installed and verified in this environment.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..models import AudioEvent, FeatureLayer, ProsodyPoint, SpeechInterval
from .errors import AnalysisFailed, AnalysisUnavailable

logger = logging.getLogger(__name__)

DECODE_SAMPLE_RATE = 16_000
ENERGY_WINDOW_SECONDS = 0.5
ENERGY_HOP_SECONDS = 0.5
SILENCE_WINDOW_SECONDS = 0.25
SILENCE_HOP_SECONDS = 0.125
SILENCE_DBFS_THRESHOLD = -45.0
MIN_SILENCE_SECONDS = 0.5
MIN_SPEECH_SECONDS = 0.25
VAD_THRESHOLD = 0.5
VAD_MIN_SILENCE_MS = 500
VAD_SPEECH_PAD_MS = 100
DBFS_FLOOR = -120.0

ANALYSIS_METHOD = (
    "faster_whisper.audio.decode_audio + silero_vad_v6.onnx + "
    "numpy_rms_energy"
)

_BASE_LIMITATIONS = [
    "Pitch and speaking-rate prosody are not produced because no verified "
    "pitch estimator is installed.",
    "No audio-event classifier is installed. audio_events contains only "
    "low-energy non-speech silence intervals; music, laughter, applause, "
    "and noise are not classified.",
    "Silence is an energy-threshold observation, not a semantic classifier.",
]


def extract_audio_features(
    media_path: str | Path,
    *,
    duration_hint: Optional[float] = None,
) -> FeatureLayer:
    """Extract audio features from a real media file.

    Failures are returned as an explicit ``FeatureLayer`` with an
    ``analysis_status`` of ``unavailable`` or ``failed``. The function does
    not raise for ordinary media problems, so a visual-only analysis can
    still proceed.
    """
    path = Path(media_path)
    limitations = list(_BASE_LIMITATIONS)
    features = FeatureLayer(
        analysis_method=ANALYSIS_METHOD,
        analysis_status="failed",
        analysis_limitations=limitations,
    )

    if not path.is_file():
        features.analysis_status = "unavailable"
        features.analysis_error = f"Media file not found: {path}"
        return features

    if path.stat().st_size == 0:
        features.analysis_status = "failed"
        features.analysis_error = f"Media file is empty: {path}"
        return features

    try:
        audio = _decode_audio(path)
    except AnalysisUnavailable as exc:
        features.analysis_status = "unavailable"
        features.analysis_error = str(exc)
        return features
    except Exception as exc:
        features.analysis_status = "failed"
        features.analysis_error = f"Audio decode failed: {exc}"
        return features

    if audio.size == 0:
        features.analysis_status = "failed"
        features.analysis_error = "Decoded audio is empty."
        return features

    if not np.isfinite(audio).all():
        features.analysis_status = "failed"
        features.analysis_error = "Decoded audio contains non-finite samples."
        return features

    duration = float(audio.size) / DECODE_SAMPLE_RATE
    if duration <= 0.0:
        features.analysis_status = "failed"
        features.analysis_error = "Decoded audio has zero duration."
        return features

    if duration_hint is not None and duration_hint > 0.0:
        # The decoded duration is authoritative; the hint is retained only
        # as a documented cross-check when they differ materially.
        if abs(duration - float(duration_hint)) > max(1.0, duration_hint * 0.1):
            limitations.append(
                "Decoded audio duration differs from job metadata "
                f"({duration:.3f}s vs {float(duration_hint):.3f}s); decoded "
                "samples were used."
            )

    source_sample_rate, source_channels = _probe_audio_stream(path)
    features.audio_duration_seconds = round(duration, 6)
    features.audio_sample_rate_hz = DECODE_SAMPLE_RATE
    features.audio_channels = source_channels
    if source_sample_rate is not None:
        limitations.append(
            f"Source audio sample rate is {source_sample_rate} Hz; analysis "
            f"resampled to {DECODE_SAMPLE_RATE} Hz mono."
        )

    # ── Short-time energy (genuine measurement) ─────────────────────
    try:
        energy_starts, energy_db = _short_time_energy(audio)
    except Exception as exc:
        features.analysis_status = "failed"
        features.analysis_error = f"Energy analysis failed: {exc}"
        return features

    prosody: list[ProsodyPoint] = []
    for start_seconds, db in zip(energy_starts, energy_db):
        if not math.isfinite(db):
            continue
        prosody.append(
            ProsodyPoint(
                time=round(start_seconds, 6),
                energy_db=round(float(db), 3),
            )
        )
    features.prosody = prosody
    if prosody:
        features.average_energy_db = round(
            float(np.mean([p.energy_db for p in prosody])), 3
        )

    # ── VAD (optional capability) ───────────────────────────────────
    speech_intervals: list[SpeechInterval] = []
    vad_available = False
    try:
        speech_intervals = _detect_speech(audio, duration)
        vad_available = True
    except Exception as exc:
        logger.warning("Silero VAD unavailable for %s: %s", path, exc)
        limitations.append(f"Speech activity unavailable: {exc}")

    features.speech_intervals = speech_intervals
    if vad_available:
        speech_duration = sum(max(0.0, i.end - i.start) for i in speech_intervals)
        features.speech_ratio = _ratio(speech_duration, duration)

    # ── Low-energy non-speech intervals (energy observation) ────────
    silence_events: list[AudioEvent] = []
    silence_available = False
    try:
        silence_candidates = _find_low_energy_intervals(
            audio,
            duration,
            threshold_db=SILENCE_DBFS_THRESHOLD,
        )
        if vad_available and speech_intervals:
            silence_candidates = _subtract_speech(
                silence_candidates,
                speech_intervals,
            )
        silence_events = [
            AudioEvent(
                event_type="silence",
                start=round(start, 6),
                end=round(end, 6),
                confidence=1.0,
                label="low_energy_non_speech",
                source="numpy_rms_energy_threshold",
            )
            for start, end in silence_candidates
            if end - start >= MIN_SILENCE_SECONDS
        ]
        silence_available = True
    except Exception as exc:
        logger.warning("Energy silence analysis failed for %s: %s", path, exc)
        limitations.append(f"Silence interval analysis failed: {exc}")

    features.audio_events = silence_events
    features.total_audio_events = len(silence_events)
    if silence_events:
        silence_duration = sum(
            max(0.0, event.end - event.start) for event in silence_events
        )
        features.silence_ratio = _ratio(silence_duration, duration)
    else:
        features.silence_ratio = 0.0

    features.analysis_limitations = limitations
    features.analysis_status = (
        "completed" if vad_available and silence_available else "partial"
    )
    return features


def _decode_audio(path: Path) -> np.ndarray:
    """Decode media to 16 kHz mono float32 using faster-whisper/PyAV."""
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise AnalysisUnavailable(
            "faster-whisper is not installed; audio decoding is unavailable."
        ) from exc

    try:
        decoded = decode_audio(str(path), sampling_rate=DECODE_SAMPLE_RATE)
    except Exception as exc:
        raise AnalysisFailed(str(exc)) from exc

    array = np.asarray(decoded, dtype=np.float32).reshape(-1)
    return array


def _probe_audio_stream(path: Path) -> tuple[Optional[int], Optional[int]]:
    """Read source sample rate/channel count without decoding samples."""
    try:
        import av

        with av.open(str(path), mode="r", metadata_errors="ignore") as container:
            if not container.streams.audio:
                return None, None
            stream = container.streams.audio[0]
            sample_rate = int(stream.codec_context.sample_rate or 0) or None
            channels = int(stream.codec_context.channels or 0) or None
            return sample_rate, channels
    except Exception:
        return None, None


def _short_time_energy(audio: np.ndarray) -> tuple[list[float], np.ndarray]:
    """Return window start times and RMS loudness in dBFS."""
    window = max(1, int(ENERGY_WINDOW_SECONDS * DECODE_SAMPLE_RATE))
    hop = max(1, int(ENERGY_HOP_SECONDS * DECODE_SAMPLE_RATE))
    starts = list(range(0, audio.size, hop))
    times: list[float] = []
    values: list[float] = []

    for start in starts:
        end = min(audio.size, start + window)
        if end - start < int(0.1 * DECODE_SAMPLE_RATE):
            continue
        chunk = audio[start:end].astype(np.float64, copy=False)
        rms = math.sqrt(float(np.mean(np.square(chunk))))
        times.append(start / DECODE_SAMPLE_RATE)
        values.append(_to_dbfs(rms))

    return times, np.asarray(values, dtype=np.float64)


def _find_low_energy_intervals(
    audio: np.ndarray,
    duration: float,
    *,
    threshold_db: float,
) -> list[tuple[float, float]]:
    """Find contiguous windows whose RMS is at or below ``threshold_db``."""
    window = max(1, int(SILENCE_WINDOW_SECONDS * DECODE_SAMPLE_RATE))
    hop = max(1, int(SILENCE_HOP_SECONDS * DECODE_SAMPLE_RATE))
    if audio.size <= window:
        starts = [0]
    else:
        starts = list(range(0, audio.size - window + 1, hop))

    if not starts:
        return []

    db_values = np.empty(len(starts), dtype=np.float64)
    for index, start in enumerate(starts):
        chunk = audio[start : start + window].astype(np.float64, copy=False)
        db_values[index] = _to_dbfs(
            math.sqrt(float(np.mean(np.square(chunk))))
        )

    low = db_values <= threshold_db
    intervals: list[tuple[float, float]] = []
    run_start: Optional[int] = None

    for index, is_low in enumerate(low):
        if is_low and run_start is None:
            run_start = index
        elif not is_low and run_start is not None:
            intervals.append(
                _run_to_interval(starts, run_start, index - 1, window, duration)
            )
            run_start = None
    if run_start is not None:
        intervals.append(
            _run_to_interval(starts, run_start, len(starts) - 1, window, duration)
        )

    return _merge_intervals(intervals, max_gap=0.05)


def _run_to_interval(
    starts: Sequence[int],
    first: int,
    last: int,
    window: int,
    duration: float,
) -> tuple[float, float]:
    start = max(0.0, starts[first] / DECODE_SAMPLE_RATE)
    end = min(duration, (starts[last] + window) / DECODE_SAMPLE_RATE)
    return start, end


def _detect_speech(
    audio: np.ndarray,
    duration: float,
) -> list[SpeechInterval]:
    """Run the bundled Silero VAD and attach mean speech probabilities."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as exc:
        raise AnalysisUnavailable(
            "faster-whisper VAD is not installed; speech activity is unavailable."
        ) from exc

    try:
        raw = get_speech_timestamps(
            audio,
            VadOptions(
                threshold=VAD_THRESHOLD,
                min_speech_duration_ms=int(MIN_SPEECH_SECONDS * 1000),
                min_silence_duration_ms=VAD_MIN_SILENCE_MS,
                speech_pad_ms=VAD_SPEECH_PAD_MS,
            ),
            sampling_rate=DECODE_SAMPLE_RATE,
        )
    except Exception as exc:
        raise AnalysisUnavailable(
            f"Silero VAD execution failed: {exc}"
        ) from exc

    intervals: list[SpeechInterval] = []
    for item in raw:
        try:
            start = max(0.0, float(item["start"]) / DECODE_SAMPLE_RATE)
            end = min(duration, float(item["end"]) / DECODE_SAMPLE_RATE)
        except (KeyError, TypeError, ValueError):
            continue
        if end <= start:
            continue
        intervals.append(
            SpeechInterval(
                start=round(start, 6),
                end=round(end, 6),
                source="silero_vad_v6_onnx",
            )
        )

    intervals = _merge_speech(intervals)
    probabilities = _speech_probabilities(audio)
    if probabilities is not None:
        for interval in intervals:
            confidence = _mean_probability(
                probabilities,
                interval.start,
                interval.end,
            )
            if confidence is not None:
                interval.confidence = round(confidence, 4)
    return intervals


def _speech_probabilities(audio: np.ndarray) -> Optional[np.ndarray]:
    """Return per-window Silero probabilities, or None if unavailable."""
    try:
        from faster_whisper.vad import get_vad_model

        window = 512
        pad = window - (audio.size % window)
        padded = np.pad(audio.astype(np.float32, copy=False), (0, pad))
        output = get_vad_model()(padded)
        return np.asarray(output, dtype=np.float64).reshape(-1)
    except Exception as exc:
        logger.warning("Silero VAD probabilities unavailable: %s", exc)
        return None


def _mean_probability(
    probabilities: np.ndarray,
    start: float,
    end: float,
) -> Optional[float]:
    window_seconds = 512.0 / DECODE_SAMPLE_RATE
    if probabilities.size == 0:
        return None
    centers = (
        np.arange(probabilities.size, dtype=np.float64) + 0.5
    ) * window_seconds
    mask = (centers >= start) & (centers <= end)
    if not np.any(mask):
        return None
    return float(np.clip(np.mean(probabilities[mask]), 0.0, 1.0))


def _merge_speech(intervals: list[SpeechInterval]) -> list[SpeechInterval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item.start, item.end))
    merged = [ordered[0]]
    for item in ordered[1:]:
        current = merged[-1]
        if item.start <= current.end + 0.01:
            current.end = max(current.end, item.end)
            if current.confidence is None:
                current.confidence = item.confidence
        else:
            merged.append(item)
    return merged


def _subtract_speech(
    intervals: list[tuple[float, float]],
    speech: list[SpeechInterval],
) -> list[tuple[float, float]]:
    pieces = list(intervals)
    for active in speech:
        next_pieces: list[tuple[float, float]] = []
        for start, end in pieces:
            if active.end <= start or active.start >= end:
                next_pieces.append((start, end))
                continue
            if start < active.start:
                next_pieces.append((start, min(end, active.start)))
            if active.end < end:
                next_pieces.append((max(start, active.end), end))
        pieces = next_pieces
    return [(start, end) for start, end in pieces if end > start]


def _merge_intervals(
    intervals: list[tuple[float, float]],
    *,
    max_gap: float,
) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        current_start, current_end = merged[-1]
        if start <= current_end + max_gap:
            merged[-1] = (current_start, max(current_end, end))
        else:
            merged.append((start, end))
    return merged


def _to_dbfs(rms: float) -> float:
    if not math.isfinite(rms) or rms <= 1e-12:
        return DBFS_FLOOR
    return max(DBFS_FLOOR, 20.0 * math.log10(rms))


def _ratio(part: float, whole: float) -> float:
    if whole <= 0.0:
        return 0.0
    return max(0.0, min(1.0, part / whole))
