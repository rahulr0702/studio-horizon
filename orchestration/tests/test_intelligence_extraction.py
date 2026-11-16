"""Regression tests for the intelligence-stage signal persistence path.

The transcription stage deliberately writes a ``not_run`` feature placeholder.
This module verifies that a completed extraction replaces that placeholder and
that routing is refreshed only after usable measurements exist.
"""

from __future__ import annotations

import uuid

import pytest

from infrastructure.database.repository import default_repository
from orchestration.tasks import intelligence
from orchestration.tasks.intelligence import _extract_and_persist_signals
from services.video_intelligence_graph.models import (
    AudioEvent,
    FeatureLayer,
    SceneCut,
    SegmentStructure,
    StructureLayer,
)
from services.video_intelligence_graph.service import VideoIntelligenceGraphService


def _video_id() -> str:
    return f"intel-{uuid.uuid4().hex[:16]}"


def test_completed_extraction_replaces_not_run_placeholder_and_refreshes_routing(
    monkeypatch: pytest.MonkeyPatch,
):
    video_id = _video_id()
    default_repository.create_job(video_id, "local")
    service = VideoIntelligenceGraphService(repo=default_repository)

    placeholder = FeatureLayer(
        analysis_status="not_run",
        analysis_method="transcription_seed",
        analysis_limitations=["not analyzed yet"],
    )
    service.save_features(video_id, placeholder)

    measured_features = FeatureLayer(
        analysis_status="completed",
        analysis_method="test_extractor",
        speech_ratio=0.8,
        silence_ratio=0.2,
        audio_events=[AudioEvent(event_type="silence", start=1.0, end=2.0)],
        total_audio_events=1,
    )
    measured_structure = StructureLayer(
        analysis_status="completed",
        analysis_method="test_extractor",
        segments=[
            SegmentStructure(
                segment_index=0,
                start=0.0,
                end=10.0,
                segment_type="scene",
                scene_cuts=[SceneCut(time=5.0, cut_type="hard", confidence=0.9)],
            )
        ],
        total_scene_cuts=1,
        total_segments=1,
    )

    monkeypatch.setattr(
        intelligence,
        "extract_media_signals",
        lambda media_path, duration_hint=None: (
            measured_features,
            measured_structure,
        ),
    )

    summary = _extract_and_persist_signals(
        video_id=video_id,
        media_path=None,
        vig=service,
    )

    assert summary["audio"]["status"] == "completed"
    assert summary["persisted"] == {"features": True, "structure": True}
    assert summary["routing_refreshed"] is True

    loaded_features = service.load_features(video_id)
    assert loaded_features is not None
    assert loaded_features.analysis_status == "completed"
    assert loaded_features.speech_ratio == 0.8
    assert loaded_features.analysis_method == "test_extractor"

    loaded_structure = service.load_structure(video_id)
    assert loaded_structure is not None
    assert loaded_structure.analysis_status == "completed"
    assert loaded_structure.total_scene_cuts == 1

    routing = service.load_routing(video_id)
    assert routing is not None
    signal_names = {
        contribution.signal.value
        for contribution in routing.classification.signal_contributions
    }
    assert "feature_speech_ratio" in signal_names
    assert "feature_audio_events" in signal_names
