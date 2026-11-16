"""
Speaker diarization engine with multi-backend support.

Defines a clean interface and multiple backends:
  1. PyAnnote Audio (best quality, requires huggingface token)
  2. MFCC + clustering via librosa + sklearn (good, zero auth)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("speaker_diarizer")


@dataclass
class SpeakerSegment:
    """A continuous segment where a single speaker is active."""
    start: float          # seconds
    end: float            # seconds
    speaker_id: str       # e.g. "SPEAKER_00", "SPEAKER_01"
    confidence: float = 1.0


@dataclass
class SpeakerLabel:
    """Metadata for a identified speaker."""
    speaker_id: str
    label: str = ""         # e.g. "Speaker A", "Host", "Guest"
    num_segments: int = 0
    total_duration: float = 0.0


# ── Backend detection ────────────────────────────────────────────────────────

def _has_pyannote() -> bool:
    try:
        import pyannote.audio  # noqa: F401
        return True
    except ImportError:
        return False


# ── Main diarizer ────────────────────────────────────────────────────────────

class SpeakerDiarizer:
    """
    Identify speakers in an audio file.

    Usage:
        diarizer = SpeakerDiarizer()
        segments = diarizer.diarize("audio.wav")
        # [SpeakerSegment(start=0.0, end=2.5, speaker_id="SPEAKER_00"),
        #  SpeakerSegment(start=2.5, end=5.0, speaker_id="SPEAKER_01"), ...]
    """

    def __init__(
        self,
        num_speakers: Optional[int] = None,
        min_segment_duration: float = 0.3,
    ) -> None:
        self.num_speakers = num_speakers
        self.min_segment_duration = min_segment_duration

    def diarize(self, audio_path: str | Path) -> list[SpeakerSegment]:
        """Run diarization with best available backend."""
        audio_path = Path(audio_path)
        if not audio_path.exists():
            logger.warning(f"Audio file not found: {audio_path}")
            return []

        if _has_pyannote():
            try:
                return self._diarize_pyannote(audio_path)
            except Exception as exc:
                logger.warning(f"PyAnnote failed, falling back: {exc}")

        return self._diarize_mfcc(audio_path)

    # ── PyAnnote backend ──────────────────────────────────────────────────

    def _diarize_pyannote(self, audio_path: Path) -> list[SpeakerSegment]:
        """Use PyAnnote Audio 3.x pipeline."""
        from pyannote.audio import Pipeline
        from pyannote.core import Segment

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=None,
        )
        diarization = pipeline(str(audio_path))

        segments: list[SpeakerSegment] = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            duration = turn.end - turn.start
            if duration >= self.min_segment_duration:
                segments.append(SpeakerSegment(
                    start=turn.start,
                    end=turn.end,
                    speaker_id=speaker,
                ))

        return segments

    # ── MFCC + clustering backend ─────────────────────────────────────────

    def _diarize_mfcc(self, audio_path: Path) -> list[SpeakerSegment]:
        """
        Speaker diarization via MFCC extraction + agglomerative clustering.

        Pipeline:
          1. Load audio at 16kHz mono
          2. Extract 20-dim MFCCs with deltas per frame (25ms window)
          3. Voice activity detection via per-frame energy
          4. Cluster speech frames with AgglomerativeClustering
          5. Merge adjacent frames with same speaker label
          6. Return SpeakerSegments
        """
        import librosa

        y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        if len(y) == 0:
            return []

        hop_length = int(0.025 * sr)  # 25ms frame step
        mfcc = librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=20,
            hop_length=hop_length, n_fft=1024,
        )
        mfcc_delta = librosa.feature.delta(mfcc)
        features = np.vstack([mfcc, mfcc_delta]).T  # (num_frames, 40)

        # Per-frame energy for VAD
        energy = librosa.feature.rms(
            y=y, hop_length=hop_length,
        )[0]  # (num_frames,)

        energy_threshold = np.percentile(energy, 15) + 1e-6
        speech_frames = np.where(energy > energy_threshold)[0]

        if len(speech_frames) < 5:
            logger.warning("Too few speech frames detected — skipping diarization")
            return []

        speech_features = features[speech_frames]

        # Clustering
        from sklearn.cluster import AgglomerativeClustering

        n_clusters = self.num_speakers or min(
            max(2, len(speech_frames) // (sr // hop_length * 5)),
            6,
        )

        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(speech_frames)

        # Build segment map: frame_index → speaker_label
        num_total = features.shape[0]
        frame_labels: np.ndarray = np.full(num_total, -1, dtype=np.int32)
        for frame_idx, label in zip(speech_frames, labels):
            frame_labels[frame_idx] = label

        # Merge consecutive frames with same label into segments
        segments: list[SpeakerSegment] = []
        frame_duration = hop_length / sr

        current_label = -1
        seg_start = 0.0

        for t in range(num_total):
            label = int(frame_labels[t])
            if label != current_label:
                if current_label >= 0:
                    seg_end = t * frame_duration
                    if seg_end - seg_start >= self.min_segment_duration:
                        segments.append(SpeakerSegment(
                            start=seg_start,
                            end=seg_end,
                            speaker_id=f"SPEAKER_{current_label:02d}",
                        ))
                    else:
                        segments.append(SpeakerSegment(
                            start=seg_start,
                            end=seg_end,
                            speaker_id=f"SPEAKER_{current_label:02d}",
                            confidence=0.5,
                        ))
                current_label = label
                seg_start = t * frame_duration

        # Last segment
        if current_label >= 0:
            seg_end = num_total * frame_duration
            segments.append(SpeakerSegment(
                start=seg_start,
                end=seg_end,
                speaker_id=f"SPEAKER_{current_label:02d}",
            ))

        return segments


# ── Mapping functions ────────────────────────────────────────────────────────

def map_speakers_to_transcript(
    speaker_segments: list[SpeakerSegment],
    transcript_words: list,
) -> list:
    """
    Assign speaker_id to each transcript word based on overlapping
    speaker segments.

    Args:
        speaker_segments: Diarization output.
        transcript_words: List of dict-like objects with 'start' and 'end'.

    Returns:
        Copy of transcript_words with 'speaker_id' added.
    """
    if not speaker_segments or not transcript_words:
        result = list(transcript_words)
        for w in result:
            if isinstance(w, dict):
                w["speaker_id"] = None
            else:
                w.speaker_id = None
        return result

    result = []
    for w in transcript_words:
        w_start = w["start"] if isinstance(w, dict) else w.start
        w_end = w["end"] if isinstance(w, dict) else w.end
        w_mid = (w_start + w_end) / 2.0

        speaker = _find_speaker_at(w_mid, speaker_segments)

        if isinstance(w, dict):
            w_copy = dict(w)
            w_copy["speaker_id"] = speaker
            result.append(w_copy)
        else:
            w.speaker_id = speaker
            result.append(w)

    return result


def map_speakers_to_segments(
    speaker_segments: list[SpeakerSegment],
    transcript_segments: list,
) -> list:
    """
    Assign speaker_id to each transcript segment.
    Uses majority vote: the speaker who speaks for the most time
    within the segment's time range.
    """
    if not speaker_segments or not transcript_segments:
        result = list(transcript_segments)
        for s in result:
            if hasattr(s, "speaker_id"):
                s.speaker_id = None
        return result

    result = []
    for seg in transcript_segments:
        s_start = seg.start if hasattr(seg, "start") else seg["start"]
        s_end = seg.end if hasattr(seg, "end") else seg["end"]
        speaker = _majority_speaker(s_start, s_end, speaker_segments)

        if hasattr(seg, "speaker_id"):
            seg.speaker_id = speaker
        elif isinstance(seg, dict):
            seg["speaker_id"] = speaker
        result.append(seg)

    return result


def _find_speaker_at(
    timestamp: float,
    segments: list[SpeakerSegment],
) -> Optional[str]:
    """Find which speaker is active at the given timestamp."""
    for seg in segments:
        if seg.start <= timestamp <= seg.end:
            return seg.speaker_id
    return None


def _majority_speaker(
    start: float,
    end: float,
    segments: list[SpeakerSegment],
) -> Optional[str]:
    """Find the speaker with the most coverage in [start, end]."""
    durations: dict[str, float] = {}
    for seg in segments:
        overlap_start = max(seg.start, start)
        overlap_end = min(seg.end, end)
        overlap = max(0, overlap_end - overlap_start)
        if overlap > 0:
            durations[seg.speaker_id] = durations.get(seg.speaker_id, 0) + overlap

    if not durations:
        return None
    return max(durations, key=durations.get)
