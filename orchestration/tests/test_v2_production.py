"""Production integration coverage for the V2 decision chain.

These tests exercise the real ``LocalPipelineCoordinator`` entry point, the
real ``detect_clips_task``, and the real ``render_clips`` task. External media
work (acquisition/normalization/transcription/intelligence and FFmpeg) is
stubbed only at the boundary; V2 generation/evaluation/ranking/portfolio/
refinement, persistence, traceability, and legacy fallback are real.
"""

from __future__ import annotations

import json
import threading
import types
import uuid
from pathlib import Path

import pytest

from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import Repository, default_repository
from infrastructure.lifecycle.job_tracker import default_job_tracker
from orchestration.local_pipeline import LocalPipelineCoordinator, fresh_stages
from orchestration.tasks.clip_detection import detect_clips_task
from orchestration.tasks.dispatch import SUPPRESS_AUTO_DISPATCH
from orchestration.tasks.rendering import render_clips
from services.segment_intelligence.models import (
    SegmentLayer,
    SegmentType,
    SemanticSegment,
)
from services.story_intelligence.models import (
    StoryBeat,
    StoryLayer,
    StoryPhase,
)
from services.transcription_engine.contracts.transcript_contracts import (
    TranscriptResult,
    TranscriptSegment as ContractTranscriptSegment,
    TranscriptWord as ContractTranscriptWord,
)
from services.video_intelligence_graph.models import (
    GraphMetadata,
    TimeRange,
    TranscriptLayer,
    TranscriptSegment as VigTranscriptSegment,
    TranscriptWord as VigTranscriptWord,
    VideoBrain,
)
from services.video_intelligence_graph.service import (
    VideoIntelligenceGraphService,
)
from services.video_intelligence_graph.versioning import GraphLayerType

VIDEO_DURATION = 36.0


def _video_id(prefix: str = "v2prod") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:18]}"


def _make_transcript(video_id: str) -> tuple[TranscriptResult, TranscriptLayer]:
    contract_segments: list[ContractTranscriptSegment] = []
    vig_segments: list[VigTranscriptSegment] = []
    full_text: list[str] = []
    for index in range(3):
        start = index * 12.0
        end = start + 12.0
        text = (
            f"Segment {index} explains a useful idea with enough detail "
            "for a standalone clip."
        )
        full_text.append(text)
        contract_words = []
        vig_words = []
        for word_index, word in enumerate(text.split()):
            word_start = start + word_index * 0.35
            word_end = min(word_start + 0.3, end)
            contract_words.append(
                ContractTranscriptWord(
                    word=word,
                    start=word_start,
                    end=word_end,
                    confidence=0.9,
                )
            )
            vig_words.append(
                VigTranscriptWord(
                    word=word,
                    start=word_start,
                    end=word_end,
                    confidence=0.9,
                )
            )
        contract_segments.append(
            ContractTranscriptSegment(
                segment_id=f"seg_{video_id}_{index}",
                index=index,
                start=start,
                end=end,
                text=text,
                confidence=0.9,
                words=contract_words,
            )
        )
        vig_segments.append(
            VigTranscriptSegment(
                text=text,
                start=start,
                end=end,
                words=vig_words,
                confidence=0.9,
            )
        )

    result = TranscriptResult(
        transcript_id=f"tx_{video_id}",
        video_id=video_id,
        duration_seconds=VIDEO_DURATION,
        model_name="test-fixture",
        segments=contract_segments,
        was_empty=False,
    )
    layer = TranscriptLayer(
        segments=vig_segments,
        full_text=" ".join(full_text),
        word_count=sum(len(segment.words) for segment in vig_segments),
    )
    return result, layer


def _make_segment_and_story_layers(
    video_id: str,
    *,
    phases: list[StoryPhase] | None = None,
) -> tuple[SegmentLayer, StoryLayer]:
    phases = phases or [
        StoryPhase.HOOK,
        StoryPhase.CLIMAX,
        StoryPhase.RESOLUTION,
    ]
    segments: list[SemanticSegment] = []
    beats: list[StoryBeat] = []
    for index, phase in enumerate(phases):
        start = index * 12.0
        end = start + 12.0
        segment_id = f"seg_{video_id}_{index}"
        text = (
            f"Segment {index} explains a useful idea with enough detail "
            "for a standalone clip."
        )
        segments.append(
            SemanticSegment(
                segment_id=segment_id,
                video_id=video_id,
                segment_index=index,
                time_range=TimeRange(start=start, end=end),
                segment_type=SegmentType.TOPIC,
                transcript_excerpt=text,
                confidence=0.9,
            )
        )
        beats.append(
            StoryBeat(
                story_beat_id=f"beat_{video_id}_{index}",
                video_id=video_id,
                beat_index=index,
                segment_ids=[segment_id],
                start=start,
                end=end,
                narrative_phase=phase,
                importance=0.85,
                confidence=0.9,
            )
        )
    return (
        SegmentLayer(
            video_id=video_id,
            segments=segments,
            total_segments=len(segments),
        ),
        StoryLayer(
            video_id=video_id,
            beats=beats,
            total_beats=len(beats),
        ),
    )


def _seed_job(
    video_id: str,
    *,
    config: dict | None = None,
    seed_vig: bool = True,
    phases: list[StoryPhase] | None = None,
) -> tuple[Path, Path, VideoIntelligenceGraphService]:
    media_dir = cfg.NORMALIZED_DIR / video_id[:2] / video_id
    media_dir.mkdir(parents=True, exist_ok=True)
    media_path = media_dir / "master.mp4"
    media_path.write_bytes(b"production-integration-test-media")

    transcript_result, transcript_layer = _make_transcript(video_id)
    transcript_path = cfg.TRANSCRIPT_DIR / f"{video_id}.json"
    transcript_path.parent.mkdir(parents=True, exist_ok=True)
    transcript_path.write_text(
        transcript_result.model_dump_json(indent=2), encoding="utf-8"
    )

    job_config = {
        "clip_count": 3,
        "profile": "tiktok",
        "caption_style": "tiktok",
        "v2_selection_enabled": True,
        "v2_legacy_fallback_enabled": True,
    }
    job_config.update(config or {})
    default_repository.create_job(
        video_id,
        "local",
        source_url=str(media_path),
        status="clip_detecting",
        config=job_config,
        stages=fresh_stages(),
    )
    default_repository.update_job(
        video_id,
        duration_seconds=VIDEO_DURATION,
    )
    default_repository.register_artifact(
        video_id,
        "normalized_video",
        str(media_path),
    )

    service = VideoIntelligenceGraphService(repo=default_repository)
    if seed_vig:
        metadata = GraphMetadata(
            video_id=video_id,
            duration_seconds=VIDEO_DURATION,
            source_type="local",
        )
        segments, story = _make_segment_and_story_layers(
            video_id, phases=phases
        )
        service.save_metadata(video_id, metadata)
        service.save_transcript(video_id, transcript_layer)
        service.save_segments(video_id, segments)
        service.save_story(video_id, story)
    return media_path, transcript_path, service


def _update_job_config(video_id: str, updates: dict) -> None:
    job = default_repository.get_job(video_id)
    config = json.loads(job.config_json or "{}")
    config.update(updates)
    default_job_tracker.update(video_id, config=config)


def _run_detect(video_id: str, transcript_path: Path) -> dict:
    token = SUPPRESS_AUTO_DISPATCH.set(True)
    try:
        eager = detect_clips_task.apply(
            kwargs={
                "video_id": video_id,
                "transcript_path": str(transcript_path),
            },
            throw=False,
        )
        return eager.result
    finally:
        SUPPRESS_AUTO_DISPATCH.reset(token)


def _overlap_ratio(a: tuple[float, float], b: tuple[float, float]) -> float:
    start = max(a[0], b[0])
    end = min(a[1], b[1])
    if end <= start:
        return 0.0
    return (end - start) / max(min(a[1] - a[0], b[1] - b[0]), 1e-6)


def test_overlap_after_boundary_movement_reverts_to_candidate_range():
    """A speech-aware extension must not create an overlapping production clip."""
    from services.boundary_refinement.models import (
        BoundaryProfile,
        BoundaryRefinementLayer,
        RefinedClip,
    )
    from services.candidate_generation.models import (
        CandidateClip as V2CandidateClip,
        CandidateGenerationLayer,
        GenerationProfile,
    )
    from services.portfolio_selection.models import (
        PortfolioProfile,
        PortfolioSelectionLayer,
        SelectedCandidate,
        SelectionEvidence,
    )
    from orchestration.v2_production import (
        ProductionSelectionPolicy,
        _finalize_refinement,
    )

    policy = ProductionSelectionPolicy.from_job_config(
        {"clip_count": 2}, source_duration=60.0
    )
    candidates = [
        V2CandidateClip(
            candidate_id="c1", video_id="v1", start_time=0.0, end_time=10.0
        ),
        V2CandidateClip(
            candidate_id="c2", video_id="v1", start_time=20.0, end_time=30.0
        ),
    ]
    selected = [
        SelectedCandidate(
            candidate_id=candidate_id,
            video_id="v1",
            selection_order=index,
            rank=index,
            composite_score=0.8,
            metadata={},
            evidence=SelectionEvidence(
                ranking_position=index, ranking_score=0.8
            ),
        )
        for index, candidate_id in enumerate(("c1", "c2"), start=1)
    ]
    portfolio = PortfolioSelectionLayer(
        video_id="v1",
        selected_candidates=selected,
        profile=PortfolioProfile(video_id="v1", total_selected=2),
    )
    cg = CandidateGenerationLayer(
        video_id="v1",
        candidates=candidates,
        total_candidates=2,
        profile=GenerationProfile(video_id="v1", total_candidates=2),
    )
    refined = [
        RefinedClip(
            candidate_id="c1",
            video_id="v1",
            original_start=0.0,
            original_end=10.0,
            refined_start=0.0,
            refined_end=25.0,
        ),
        RefinedClip(
            candidate_id="c2",
            video_id="v1",
            original_start=20.0,
            original_end=30.0,
            refined_start=20.0,
            refined_end=30.0,
        ),
    ]
    layer = BoundaryRefinementLayer(
        video_id="v1",
        refined_clips=refined,
        profile=BoundaryProfile(video_id="v1", total_refined=2),
    )

    corrected, corrections = _finalize_refinement(
        layer,
        portfolio,
        cg,
        policy,
        source_duration=60.0,
    )

    by_id = {clip.candidate_id: clip for clip in corrected.refined_clips}
    assert by_id["c1"].refined_start == 0.0
    assert by_id["c1"].refined_end == 10.0
    assert by_id["c2"].refined_end == 30.0
    assert any("overlap policy" in item for item in corrections)
    assert by_id["c1"].metadata["production_policy_corrections"]


def test_legacy_baseline_then_v2_success_and_traceability():
    video_id = _video_id()
    _, transcript_path, service = _seed_job(video_id)

    # Capture the legacy baseline first, using the same production task.
    _update_job_config(video_id, {"v2_selection_enabled": False})
    legacy = _run_detect(video_id, transcript_path)
    assert legacy["success"] is True
    assert legacy["selection_source"] == "legacy"
    assert legacy["v2_status"] == "disabled"
    legacy_records = default_repository.get_clip_candidates(video_id)
    assert legacy_records
    legacy_snapshot = [
        (record.clip_id, record.start_time, record.end_time)
        for record in legacy_records
    ]

    # Re-run the real production task with V2 enabled.
    _update_job_config(video_id, {"v2_selection_enabled": True})
    default_repository.update_job(video_id, status="clip_detecting")
    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "v2"
    assert result["v2_status"] == "success"
    assert result["v2_trace_saved"] is True
    assert result["v2_failure"] is None
    assert result["clip_count"] == 3
    assert result["requested_clip_count"] == 3
    assert result["v2_candidate_count"] == 3
    assert result["v2_selected_count"] == 3

    records = default_repository.get_clip_candidates(video_id)
    assert len(records) == 3
    assert {record.clip_id for record in records} != {
        clip_id for clip_id, _, _ in legacy_snapshot
    }

    ranges = [(record.start_time, record.end_time) for record in records]
    for start, end in ranges:
        assert 5.0 <= (end - start) <= 60.0
    for index, first in enumerate(ranges):
        for second in ranges[index + 1 :]:
            assert _overlap_ratio(first, second) <= 0.3 + 1e-6
    assert len(set((round(s, 3), round(e, 3)) for s, e in ranges)) == 3

    brain = service.load_all(video_id)
    assert brain.candidate_generation is not None
    assert brain.candidate_evaluation is not None
    assert brain.candidate_ranking is not None
    assert brain.portfolio_selection is not None
    assert brain.boundary_refinement is not None
    assert brain.decision_trace is not None
    assert {
        "candidate_generation",
        "candidate_evaluation",
        "candidate_ranking",
        "portfolio_selection",
        "boundary_refinement",
        "decision_trace",
    }.issubset(set(brain.populated_layers))

    trace = service.load_decision_trace(video_id)
    assert trace is not None
    assert trace.selection_source == "v2"
    assert len(trace.traces) == 3
    assert [item.candidate_id for item in trace.traces] == [
        record.clip_id for record in records
    ]
    for item, record in zip(trace.traces, records):
        assert item.production is not None
        assert item.production.clip_id == record.clip_id
        assert item.production.start_time == pytest.approx(record.start_time)
        assert item.production.end_time == pytest.approx(record.end_time)
        assert item.selection is not None
        assert item.refinement is not None
        assert item.refinement.refined_start == pytest.approx(
            record.start_time
        )
        assert item.refinement.refined_end == pytest.approx(record.end_time)
        assert item.refinement.speech_boundary
        assert item.refinement.speech_boundary["word_timings_available"] is True
        assert "candidate_generation" in item.layer_refs
        assert "boundary_refinement" in item.layer_refs

    job = default_repository.get_job(video_id)
    job_config = json.loads(job.config_json or "{}")
    assert job_config["selection_source"] == "v2"
    assert job_config["v2_status"] == "success"
    assert job_config["v2_trace_saved"] is True
    assert job_config["clip_count_requested"] == 3


def test_v2_no_candidates_falls_back_observably():
    video_id = _video_id("v2none")
    _, transcript_path, service = _seed_job(
        video_id,
        phases=[StoryPhase.CONTEXT, StoryPhase.CONTEXT, StoryPhase.CONTEXT],
    )

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "legacy_fallback"
    assert result["v2_status"] == "fallback"
    assert result["v2_failure"]["code"] == "no_candidates"
    assert result["v2_failure"]["stage"] == "candidate_generation"
    assert "V2 selection failed" in (result["clip_count_note"] or "")
    assert default_repository.get_clip_candidates(video_id)
    assert service.load_candidate_generation(video_id) is None
    assert service.load_decision_trace(video_id) is None


def test_v2_missing_required_layer_falls_back():
    video_id = _video_id("v2missing")
    _, transcript_path, service = _seed_job(video_id, seed_vig=False)

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "legacy_fallback"
    assert result["v2_failure"]["code"] == "transcript_layer_unavailable"
    assert default_repository.get_clip_candidates(video_id)
    assert service.load_candidate_generation(video_id) is None


def test_v2_engine_exception_falls_back(monkeypatch):
    video_id = _video_id("v2boom")
    _, transcript_path, _ = _seed_job(video_id)

    from services.candidate_generation.engine import CandidateGenerationEngine

    def boom(self, brain):
        raise RuntimeError("synthetic generation failure")

    monkeypatch.setattr(CandidateGenerationEngine, "generate", boom)

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "legacy_fallback"
    assert result["v2_failure"]["code"] == "unexpected_error"
    assert "synthetic generation failure" in result["v2_failure"]["message"]


def test_v2_persistence_failure_clears_partial_layers_and_falls_back(
    monkeypatch,
):
    video_id = _video_id("v2persist")
    _, transcript_path, service = _seed_job(video_id)

    def fail_save(self, video_id, layer):
        raise RuntimeError("synthetic graph write failure")

    monkeypatch.setattr(
        VideoIntelligenceGraphService,
        "save_candidate_ranking",
        fail_save,
    )

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "legacy_fallback"
    assert (
        result["v2_failure"]["code"]
        == "decision_layer_persistence_failed"
    )
    assert service.load_candidate_generation(video_id) is None
    assert service.load_candidate_evaluation(video_id) is None
    assert service.load_candidate_ranking(video_id) is None
    assert service.load_decision_trace(video_id) is None
    assert default_repository.get_clip_candidates(video_id)


def test_v2_trace_persistence_failure_falls_back_after_records(
    monkeypatch,
):
    video_id = _video_id("v2tracefail")
    _, transcript_path, service = _seed_job(video_id)

    def fail_trace(self, video_id, trace):
        raise RuntimeError("synthetic trace write failure")

    monkeypatch.setattr(
        VideoIntelligenceGraphService,
        "save_decision_trace",
        fail_trace,
    )

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is True
    assert result["selection_source"] == "legacy_fallback"
    assert result["v2_trace_saved"] is False
    assert result["v2_failure"]["code"] in {
        "production_persistence_failed",
        "decision_trace_persistence_failed",
    }
    assert service.load_decision_trace(video_id) is None
    assert service.load_candidate_generation(video_id) is None
    assert default_repository.get_clip_candidates(video_id)


def test_v2_failure_with_fallback_disabled_fails_job():
    video_id = _video_id("v2nofallback")
    _, transcript_path, _ = _seed_job(
        video_id,
        config={"v2_legacy_fallback_enabled": False},
        phases=[StoryPhase.CONTEXT, StoryPhase.CONTEXT, StoryPhase.CONTEXT],
    )

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is False
    assert "fallback is disabled" in (result["error"] or "")
    job = default_repository.get_job(video_id)
    assert job.status == "failed"
    assert "V2 selection failed" in (job.error_message or "")


def test_impossible_policy_is_rejected_explicitly(monkeypatch):
    video_id = _video_id("v2impossible")
    _, transcript_path, _ = _seed_job(
        video_id,
        config={"v2_legacy_fallback_enabled": False, "clip_count": 3},
    )
    monkeypatch.setattr(cfg, "V2_MAX_CANDIDATES_TOTAL", 1)

    result = _run_detect(video_id, transcript_path)

    assert result["success"] is False
    assert "candidate_pool_too_small" in (result["error"] or "")
    assert default_repository.get_job(video_id).status == "failed"


def test_local_pipeline_coordinator_uses_v2_and_renderer_receives_ranges(
    monkeypatch,
):
    video_id = _video_id("v2local")
    media_path, transcript_path, service = _seed_job(
        video_id, config={"clip_count": 2}
    )

    captured: list[tuple[float, float]] = []

    def fake_render_clip(*, source_path, clip, export_profile, output_dir):
        captured.append((clip.start_time, clip.end_time))
        return types.SimpleNamespace(
            success=True,
            output_path=str(Path(output_dir) / f"{clip.clip_id}.mp4"),
            duration_ms=100.0,
            output_size_bytes=1024,
            ffmpeg_command=["ffmpeg", "-version"],
            error=None,
        )

    monkeypatch.setattr(
        "orchestration.tasks.rendering.default_render_orchestrator.render_clip",
        fake_render_clip,
    )
    # The fake renderer writes no MP4; the export quality gate (tested on real
    # files in services/video_rendering_engine/tests/test_quality.py) is not
    # what this test is about.
    monkeypatch.setattr("orchestration.tasks.rendering._quality_gate", lambda *a, **k: None)

    calls: list[str] = []
    coordinator = LocalPipelineCoordinator()

    def fake_run_task(task_name: str, **kwargs):
        calls.append(task_name)
        if task_name.endswith(".acquisition.acquire"):
            return {
                "success": True,
                "artifact_paths": {
                    "normalized_video": str(media_path),
                    "audio": str(media_path),
                },
            }
        if task_name.endswith(".normalization.normalise"):
            return {
                "success": True,
                "normalized_path": str(media_path),
                "audio_path": str(media_path),
            }
        if task_name.endswith(".transcription.transcribe"):
            return {
                "success": True,
                "transcript_path": str(transcript_path),
                "segment_count": 3,
                "was_empty": False,
            }
        if task_name.endswith(".intelligence.run_pipeline"):
            return {"success": True}
        if task_name.endswith(".clip_detection.detect"):
            token = SUPPRESS_AUTO_DISPATCH.set(True)
            try:
                return detect_clips_task.apply(
                    kwargs=kwargs, throw=False
                ).result
            finally:
                SUPPRESS_AUTO_DISPATCH.reset(token)
        if task_name.endswith(".rendering.render_clips"):
            token = SUPPRESS_AUTO_DISPATCH.set(True)
            try:
                return render_clips.apply(
                    kwargs=kwargs, throw=False
                ).result
            finally:
                SUPPRESS_AUTO_DISPATCH.reset(token)
        if task_name.endswith(".export.export_clips"):
            return {
                "success": True,
                "export_count": len(kwargs.get("clip_ids") or []),
            }
        raise AssertionError(f"Unexpected task: {task_name}")

    coordinator._run_task = fake_run_task
    coordinator._run_job(video_id, threading.Event())

    job = default_repository.get_job(video_id)
    assert job.status == "completed", job.error_message
    job_config = json.loads(job.config_json or "{}")
    assert job_config["selection_source"] == "v2"
    assert job_config["v2_status"] == "success"
    assert job_config["clip_count_requested"] == 2

    records = default_repository.get_clip_candidates(video_id)
    assert len(records) == 2
    record_ranges = {
        (round(record.start_time, 4), round(record.end_time, 4))
        for record in records
    }
    assert set((round(start, 4), round(end, 4)) for start, end in captured) == (
        record_ranges
    )

    rendering = service.load_rendering(video_id)
    assert rendering is not None
    assert len(rendering.rendered_clips) == 2
    trace = service.load_decision_trace(video_id)
    assert trace is not None
    assert len(trace.traces) == 2
    for item in trace.traces:
        assert item.rendering is not None
        assert item.rendering.success is True
        assert "rendering" in item.layer_refs

    assert any(
        name.endswith(".clip_detection.detect") for name in calls
    )
    assert any(
        name.endswith(".rendering.render_clips") for name in calls
    )


def test_replace_clip_candidates_is_atomic(monkeypatch):
    video_id = _video_id("atomic")
    default_repository.create_job(video_id, "local", status="clip_detecting")
    default_repository.save_clip_candidates(
        video_id,
        [
            {
                "clip_id": f"{video_id}_old_1",
                "rank": 1,
                "start_time": 0.0,
                "end_time": 6.0,
            },
            {
                "clip_id": f"{video_id}_old_2",
                "rank": 2,
                "start_time": 10.0,
                "end_time": 16.0,
            },
        ],
    )
    original = Repository._clip_record_from_dict
    calls = {"count": 0}

    def flaky(video_id, clip_data, job_id=None):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("synthetic record failure")
        return original(video_id, clip_data, job_id)

    monkeypatch.setattr(
        Repository,
        "_clip_record_from_dict",
        staticmethod(flaky),
    )

    with pytest.raises(RuntimeError):
        default_repository.replace_clip_candidates(
            video_id,
            [
                {
                    "clip_id": f"{video_id}_new_1",
                    "rank": 1,
                    "start_time": 20.0,
                    "end_time": 26.0,
                },
                {
                    "clip_id": f"{video_id}_new_2",
                    "rank": 2,
                    "start_time": 30.0,
                    "end_time": 36.0,
                },
            ],
        )

    records = default_repository.get_clip_candidates(video_id)
    assert {record.clip_id for record in records} == {
        f"{video_id}_old_1",
        f"{video_id}_old_2",
    }
