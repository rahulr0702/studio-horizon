"""Media signal extraction orchestration.

The audio and visual extractors are independent: one modality may fail while
the other still produces genuine measurements. Every result carries explicit
analysis metadata so missing or failed analysis is never mistaken for a
measured zero.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from ..models import FeatureLayer, StructureLayer


def extract_media_signals(
    media_path: str | Path | None,
    *,
    duration_hint: Optional[float] = None,
) -> tuple[FeatureLayer, StructureLayer]:
    """Extract audio features and visual structure from one media file.

    Returns ``(FeatureLayer, StructureLayer)``. The layers are always valid
    models; callers should inspect ``analysis_status`` before treating empty
    collections as observations.
    """
    if media_path is None:
        reason = "No media path was supplied; no signals were extracted."
        return _unavailable_layers(reason)

    path = Path(media_path)
    if not path.is_file():
        reason = f"Media file not found: {path}"
        return _unavailable_layers(reason)

    try:
        from .audio import extract_audio_features

        features = extract_audio_features(
            path,
            duration_hint=duration_hint,
        )
    except Exception as exc:  # defensive: extractor should return a layer
        features = FeatureLayer(
            analysis_status=(
                "unavailable" if isinstance(exc, ImportError) else "failed"
            ),
            analysis_method="media_signal_extractor",
            analysis_error=f"Audio extractor could not run: {exc}",
            analysis_limitations=[
                "No audio signals were produced because the extractor failed "
                "to initialize."
            ],
        )

    try:
        from .visual import extract_visual_structure

        structure = extract_visual_structure(
            path,
            duration_hint=duration_hint,
        )
    except Exception as exc:  # defensive: extractor should return a layer
        structure = StructureLayer(
            analysis_status=(
                "unavailable" if isinstance(exc, ImportError) else "failed"
            ),
            analysis_method="media_signal_extractor",
            analysis_error=f"Visual extractor could not run: {exc}",
            analysis_limitations=[
                "No visual signals were produced because the extractor failed "
                "to initialize."
            ],
        )

    return features, structure


def summarize_extraction(
    features: FeatureLayer,
    structure: StructureLayer,
) -> dict[str, Any]:
    """Return a compact, persistence-safe summary for logs and task results."""
    return {
        "audio": {
            "status": features.analysis_status,
            "duration_seconds": features.audio_duration_seconds,
            "sample_rate_hz": features.audio_sample_rate_hz,
            "channels": features.audio_channels,
            "speech_interval_count": len(features.speech_intervals),
            "speech_ratio": features.speech_ratio,
            "silence_ratio": features.silence_ratio,
            "audio_event_count": len(features.audio_events),
            "prosody_point_count": len(features.prosody),
            "average_energy_db": features.average_energy_db,
            "error": features.analysis_error,
            "limitations": list(features.analysis_limitations),
        },
        "visual": {
            "status": structure.analysis_status,
            "duration_seconds": structure.video_duration_seconds,
            "frame_rate": structure.frame_rate,
            "width": structure.width,
            "height": structure.height,
            "sampled_frame_count": structure.sampled_frame_count,
            "sample_interval_seconds": structure.sample_interval_seconds,
            "scene_cut_count": structure.total_scene_cuts,
            "segment_count": structure.total_segments,
            "error": structure.analysis_error,
            "limitations": list(structure.analysis_limitations),
        },
    }


def _unavailable_layers(reason: str) -> tuple[FeatureLayer, StructureLayer]:
    features = FeatureLayer(
        analysis_status="unavailable",
        analysis_method="media_signal_extractor",
        analysis_error=reason,
        analysis_limitations=[
            "No audio signals were extracted because no readable media was "
            "available."
        ],
    )
    structure = StructureLayer(
        analysis_status="unavailable",
        analysis_method="media_signal_extractor",
        analysis_error=reason,
        analysis_limitations=[
            "No visual signals were extracted because no readable media was "
            "available."
        ],
    )
    return features, structure
