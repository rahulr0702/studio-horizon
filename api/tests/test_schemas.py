"""
Tests for Pydantic schema validation.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas.health import HealthResponse, LivenessResponse, ReadinessResponse
from api.schemas.jobs import (
    JobCreateRequest,
    JobCreateResponse,
    JobListQuery,
    JobStatusResponse,
    JobState,
)
from api.schemas.clips import ClipCandidateResponse, ClipListQuery
from api.schemas.artifacts import ArtifactResponse, ArtifactListResponse
from api.schemas.pagination import PaginationParams


class TestHealthSchemas:
    """Verify health check schema validation."""

    def test_liveness_response(self):
        resp = LivenessResponse(alive=True)
        assert resp.alive is True

    def test_readiness_response(self):
        resp = ReadinessResponse(ready=True, checks={"db": True})
        assert resp.ready is True
        assert resp.checks["db"] is True

    def test_health_response_defaults(self):
        resp = HealthResponse(status="healthy")
        assert resp.status == "healthy"
        assert resp.version == "1.0.0"
        assert "timestamp" in resp.model_dump()


class TestJobSchemas:
    """Verify job schema validation."""

    def test_job_create_youtube_valid(self):
        req = JobCreateRequest(source_type="youtube", source_url="https://youtu.be/test")
        assert req.source_type == "youtube"

    def test_job_create_local_valid(self):
        req = JobCreateRequest(source_type="local", local_file_path="/tmp/test.mp4")
        assert req.source_type == "local"

    def test_job_create_youtube_missing_url(self):
        with pytest.raises(ValidationError):
            JobCreateRequest(source_type="youtube")

    def test_job_create_local_missing_path(self):
        with pytest.raises(ValidationError):
            JobCreateRequest(source_type="local")

    def test_job_create_invalid_source_type(self):
        with pytest.raises(ValidationError):
            JobCreateRequest(source_type="invalid")

    def test_job_create_response(self):
        resp = JobCreateResponse(
            job_id="abc123",
            api_url="/api/v1/jobs/abc123",
        )
        assert resp.job_id == "abc123"
        assert resp.status == JobState.QUEUED  # Default

    def test_job_status_response(self):
        resp = JobStatusResponse(
            video_id="abc123",
            status=JobState.COMPLETED,
            source_type="youtube",
        )
        assert resp.video_id == "abc123"
        assert resp.status == JobState.COMPLETED

    def test_job_list_query_defaults(self):
        query = JobListQuery()
        assert query.limit == 50
        assert query.offset == 0
        assert query.status is None

    def test_job_list_query_validation(self):
        with pytest.raises(ValidationError):
            JobListQuery(limit=1000)  # Exceeds max 500


class TestClipSchemas:
    """Verify clip schema validation."""

    def test_clip_candidate_response(self):
        resp = ClipCandidateResponse(
            clip_id="clip1",
            rank=1,
            start_time=10.0,
            end_time=20.0,
            engagement_score=0.85,
            duration_seconds=10.0,
        )
        assert resp.clip_id == "clip1"
        assert resp.rank == 1
        assert resp.engagement_score == 0.85

    def test_clip_list_query_defaults(self):
        query = ClipListQuery()
        assert query.max_results == 50
        assert query.min_score is None

    def test_clip_list_query_validation(self):
        with pytest.raises(ValidationError):
            ClipListQuery(max_results=1000)  # Exceeds max 500


class TestArtifactSchemas:
    """Verify artifact schema validation."""

    def test_artifact_response(self):
        resp = ArtifactResponse(
            artifact_id="art1",
            video_id="vid1",
            artifact_type="normalized_video",
            file_path="/tmp/video.mp4",
        )
        assert resp.artifact_id == "art1"
        assert resp.artifact_type == "normalized_video"

    def test_artifact_list_response(self):
        resp = ArtifactListResponse(video_id="vid1")
        assert resp.video_id == "vid1"
        assert resp.total == 0
        assert resp.total_size_bytes == 0


class TestPaginationSchemas:
    """Verify pagination schema validation."""

    def test_pagination_params_defaults(self):
        params = PaginationParams()
        assert params.limit == 50
        assert params.offset == 0

    def test_pagination_params_validation(self):
        with pytest.raises(ValidationError):
            PaginationParams(limit=600)  # Exceeds max 500

        with pytest.raises(ValidationError):
            PaginationParams(offset=-1)
