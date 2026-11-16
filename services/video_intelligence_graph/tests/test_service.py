"""
tests/test_service.py

Integration tests for VideoIntelligenceGraphService.

Uses a real SQLite database via the Repository test fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from services.boundary_refinement.models import (
    BoundaryAdjustment,
    BoundaryEvidence,
    BoundaryProfile,
    BoundaryRefinementLayer,
    RefinedClip,
)
from services.portfolio_selection.models import (
    PortfolioProfile,
    PortfolioSelectionLayer,
    RejectedCandidate,
    SelectedCandidate,
)
from services.rendering_engine.models import (
    RenderArtifacts,
    RenderStatistics,
    RenderedClip,
    RenderingLayer,
)
from services.video_intelligence_graph.models import (
    CandidateLayer,
    ClipCandidateV2,
    FeatureLayer,
    GraphMetadata,
    OutputLayer,
    ProsodyPoint,
    StructureLayer,
    TranscriptLayer,
    TranscriptSegment,
)
from services.video_intelligence_graph.service import VideoIntelligenceGraphService
from services.video_intelligence_graph.versioning import GraphLayerType


@pytest.fixture
def repo_and_service(tmp_path):
    from infrastructure.config import InfrastructureConfig
    from infrastructure.database.repository import Repository

    config = InfrastructureConfig()
    config.DATABASE_URL = f"sqlite:///{tmp_path / 'test_graph.db'}"
    config.STORAGE_BASE = tmp_path

    repo = Repository(config=config)
    repo.create_job("vid_001", "youtube")
    service = VideoIntelligenceGraphService(repo=repo)
    return repo, service


def _portfolio_layer() -> PortfolioSelectionLayer:
    return PortfolioSelectionLayer(
        video_id="vid_001",
        selected_candidates=[
            SelectedCandidate(
                candidate_id="c1",
                video_id="vid_001",
                selection_order=1,
                rank=1,
                composite_score=0.9,
                selection_reason="best overall",
                selection_confidence=0.8,
                decision_trace="ranked first by composite score",
                metadata={"source": "candidate_ranking"},
            )
        ],
        rejected_candidates=[
            RejectedCandidate(
                candidate_id="c2",
                video_id="vid_001",
                rank=2,
                composite_score=0.5,
                rejection_reason="overlap",
            )
        ],
        profile=PortfolioProfile(
            video_id="vid_001",
            total_available=2,
            total_selected=1,
            total_rejected=1,
            selection_ratio=0.5,
            portfolio_quality_score=0.9,
            has_selection=True,
        ),
        constraints_applied=["max_clips"],
        objectives_applied=["quality"],
    )


def _boundary_layer() -> BoundaryRefinementLayer:
    return BoundaryRefinementLayer(
        video_id="vid_001",
        refined_clips=[
            RefinedClip(
                candidate_id="c1",
                video_id="vid_001",
                original_start=1.0,
                original_end=10.0,
                refined_start=0.5,
                refined_end=11.0,
                adjustment=BoundaryAdjustment(
                    start_delta=-0.5,
                    end_delta=1.0,
                    direction="extend_both",
                    reason="align to scene cut",
                    confidence=0.8,
                    primary_signal="scene_cut",
                ),
                evidence=BoundaryEvidence(
                    decision_trace="extended to the nearest scene cut",
                ),
                metadata={"source": "portfolio_selection"},
            )
        ],
        profile=BoundaryProfile(
            video_id="vid_001",
            total_refined=1,
            total_adjusted=1,
            refinement_ratio=1.0,
            average_start_delta=-0.5,
            average_end_delta=1.0,
            average_confidence=0.8,
            has_refinement=True,
        ),
        constraints_applied=["max_start_extension"],
        signals_applied=["scene_cut"],
    )


def _rendering_layer() -> RenderingLayer:
    return RenderingLayer(
        video_id="vid_001",
        rendered_clips=[
            RenderedClip(
                candidate_id="c1",
                video_id="vid_001",
                refined_start=0.5,
                refined_end=11.0,
                output_path="/tmp/c1.mp4",
                output_size_bytes=1234,
                output_duration=10.5,
                encoding_profile="master",
                ffmpeg_command="ffmpeg -i input.mp4 -ss 0.5 -to 11.0 c1.mp4",
                rendering_duration_ms=100.0,
                ffmpeg_duration_ms=80.0,
                success=True,
            )
        ],
        statistics=RenderStatistics(
            total_requested=1,
            total_rendered=1,
            total_duration_ms=100.0,
            total_output_bytes=1234,
            total_rendering_duration_ms=100.0,
            average_rendering_duration_ms=100.0,
            average_output_bytes=1234.0,
            success_rate=1.0,
            output_directory="/tmp",
        ),
        artifacts=RenderArtifacts(
            output_directory="/tmp",
            clip_count=1,
            total_size_bytes=1234,
            clip_files=["/tmp/c1.mp4"],
        ),
    )


class TestVideoIntelligenceGraphService:

    def test_save_and_load_metadata(self, repo_and_service):
        _, svc = repo_and_service
        meta = GraphMetadata(
            video_id="vid_001",
            title="Test Video",
            duration_seconds=600.0,
        )
        svc.save_metadata("vid_001", meta)

        loaded = svc.load_metadata("vid_001")
        assert loaded is not None
        assert loaded.title == "Test Video"
        assert loaded.duration_seconds == 600.0

    def test_save_and_load_transcript(self, repo_and_service):
        _, svc = repo_and_service
        transcript = TranscriptLayer(
            segments=[
                TranscriptSegment(text="hello", start=0.0, end=2.0),
            ],
            full_text="hello",
            word_count=1,
        )
        svc.save_transcript("vid_001", transcript)

        loaded = svc.load_transcript("vid_001")
        assert loaded is not None
        assert loaded.full_text == "hello"
        assert len(loaded.segments) == 1

    def test_save_and_load_features(self, repo_and_service):
        _, svc = repo_and_service
        features = FeatureLayer(
            prosody=[ProsodyPoint(time=1.0, energy_db=-18.0)],
            average_energy_db=-18.0,
        )
        svc.save_features("vid_001", features)

        loaded = svc.load_features("vid_001")
        assert loaded is not None
        assert loaded.average_energy_db == -18.0
        assert len(loaded.prosody) == 1

    def test_save_and_load_structure(self, repo_and_service):
        _, svc = repo_and_service
        from services.video_intelligence_graph.models import SceneCut, SegmentStructure
        structure = StructureLayer(
            segments=[
                SegmentStructure(
                    segment_index=0, start=0.0, end=30.0,
                    scene_cuts=[SceneCut(time=15.0, cut_type="hard")],
                ),
            ],
            total_scene_cuts=1,
            total_segments=1,
        )
        svc.save_structure("vid_001", structure)

        loaded = svc.load_structure("vid_001")
        assert loaded is not None
        assert loaded.total_segments == 1
        assert loaded.segments[0].scene_cuts[0].time == 15.0

    def test_save_and_load_candidates(self, repo_and_service):
        _, svc = repo_and_service
        candidates = CandidateLayer(
            candidates=[
                ClipCandidateV2(
                    clip_id="c1", video_id="vid_001",
                    start_time=0.0, end_time=10.0,
                    engagement_score=0.85,
                ),
            ],
            total_candidates=1,
        )
        svc.save_candidates("vid_001", candidates)

        loaded = svc.load_candidates("vid_001")
        assert loaded is not None
        assert loaded.total_candidates == 1
        assert loaded.candidates[0].engagement_score == 0.85

    def test_save_and_load_output(self, repo_and_service):
        _, svc = repo_and_service
        output = OutputLayer(
            ranked_clips=[
                ClipCandidateV2(
                    clip_id="c1", video_id="vid_001",
                    start_time=0.0, end_time=10.0,
                    engagement_score=0.85,
                ),
            ],
            total_ranked=1,
            total_duration_seconds=10.0,
            ranking_strategy="engagement_first",
        )
        svc.save_output("vid_001", output)

        loaded = svc.load_output("vid_001")
        assert loaded is not None
        assert loaded.total_ranked == 1
        assert loaded.ranking_strategy == "engagement_first"

    def test_save_and_load_portfolio_selection(self, repo_and_service):
        _, svc = repo_and_service
        portfolio = _portfolio_layer()

        svc.save_portfolio_selection("vid_001", portfolio)

        loaded = svc.load_portfolio_selection("vid_001")
        assert loaded is not None
        assert loaded.video_id == "vid_001"
        assert loaded.selected_candidates[0].candidate_id == "c1"
        assert loaded.selected_candidates[0].selection_reason == "best overall"
        assert loaded.rejected_candidates[0].candidate_id == "c2"
        assert loaded.rejected_candidates[0].rejection_reason == "overlap"
        assert loaded.profile.has_selection is True
        assert loaded.constraints_applied == ["max_clips"]

    def test_save_and_load_boundary_refinement(self, repo_and_service):
        _, svc = repo_and_service
        refinement = _boundary_layer()

        svc.save_boundary_refinement("vid_001", refinement)

        loaded = svc.load_boundary_refinement("vid_001")
        assert loaded is not None
        assert loaded.video_id == "vid_001"
        clip = loaded.refined_clips[0]
        assert clip.candidate_id == "c1"
        assert clip.original_start == 1.0
        assert clip.refined_start == 0.5
        assert clip.refined_end == 11.0
        assert clip.adjustment.primary_signal == "scene_cut"
        assert clip.evidence.decision_trace
        assert loaded.profile.has_refinement is True

    def test_save_and_load_rendering(self, repo_and_service):
        _, svc = repo_and_service
        rendering = _rendering_layer()

        svc.save_rendering("vid_001", rendering)

        loaded = svc.load_rendering("vid_001")
        assert loaded is not None
        assert loaded.video_id == "vid_001"
        clip = loaded.rendered_clips[0]
        assert clip.candidate_id == "c1"
        assert clip.output_path == "/tmp/c1.mp4"
        assert clip.success is True
        assert loaded.statistics is not None
        assert loaded.statistics.success_rate == 1.0
        assert loaded.artifacts is not None
        assert loaded.artifacts.clip_files == ["/tmp/c1.mp4"]

    def test_load_all_preserves_candidate_id_relationships(
        self, repo_and_service
    ):
        _, svc = repo_and_service
        svc.save_metadata("vid_001", GraphMetadata(video_id="vid_001"))
        svc.save_portfolio_selection("vid_001", _portfolio_layer())
        svc.save_boundary_refinement("vid_001", _boundary_layer())
        svc.save_rendering("vid_001", _rendering_layer())

        brain = svc.load_all("vid_001")

        assert brain.portfolio_selection is not None
        assert brain.boundary_refinement is not None
        assert brain.rendering is not None
        selected_id = brain.portfolio_selection.selected_candidates[0].candidate_id
        refined_id = brain.boundary_refinement.refined_clips[0].candidate_id
        rendered_id = brain.rendering.rendered_clips[0].candidate_id
        assert selected_id == refined_id == rendered_id == "c1"
        assert "portfolio_selection" in brain.populated_layers
        assert "boundary_refinement" in brain.populated_layers
        assert "rendering" in brain.populated_layers

    def test_layer_exists(self, repo_and_service):
        _, svc = repo_and_service
        assert svc.layer_exists("vid_001", GraphLayerType.METADATA) is False

        meta = GraphMetadata(video_id="vid_001")
        svc.save_metadata("vid_001", meta)
        assert svc.layer_exists("vid_001", GraphLayerType.METADATA) is True

    def test_all_layers_exist(self, repo_and_service):
        _, svc = repo_and_service
        status = svc.all_layers_exist("vid_001")
        assert all(v is False for v in status.values())

        meta = GraphMetadata(video_id="vid_001")
        svc.save_metadata("vid_001", meta)
        status = svc.all_layers_exist("vid_001")
        assert status[GraphLayerType.METADATA] is True
        assert status[GraphLayerType.TRANSCRIPT] is False

    def test_load_all(self, repo_and_service):
        _, svc = repo_and_service
        meta = GraphMetadata(video_id="vid_001")
        svc.save_metadata("vid_001", meta)

        brain = svc.load_all("vid_001")
        assert brain.metadata is not None
        assert brain.metadata.video_id == "vid_001"
        assert brain.transcript is None
        assert "metadata" in brain.populated_layers
        assert brain.is_complete is False

    def test_delete_video_graph(self, repo_and_service):
        _, svc = repo_and_service
        meta = GraphMetadata(video_id="vid_001")
        svc.save_metadata("vid_001", meta)

        deleted = svc.delete_video_graph("vid_001")
        assert deleted == 1
        assert svc.layer_exists("vid_001", GraphLayerType.METADATA) is False

    def test_load_nonexistent_returns_none(self, repo_and_service):
        _, svc = repo_and_service
        assert svc.load_metadata("vid_001") is None
        assert svc.load_transcript("vid_001") is None
        assert svc.load_features("vid_001") is None
        assert svc.load_structure("vid_001") is None
        assert svc.load_candidates("vid_001") is None
        assert svc.load_output("vid_001") is None
        assert svc.load_portfolio_selection("vid_001") is None
        assert svc.load_boundary_refinement("vid_001") is None
        assert svc.load_rendering("vid_001") is None
