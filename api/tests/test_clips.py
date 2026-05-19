"""
Tests for clip candidate endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestClipEndpoints:
    """Verify clip retrieval endpoints."""

    def test_list_clips_nonexistent_job(self, client: TestClient):
        response = client.get("/api/v1/jobs/nonexistent/clips")
        assert response.status_code == 404

    def test_list_clips_missing_job(self, client: TestClient):
        response = client.get("/api/v1/jobs/0000000000000000/clips")
        assert response.status_code == 404

    def test_clips_response_structure(self, client: TestClient):
        # Create job, then check clips endpoint
        create_resp = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/clip_test",
        })
        assert create_resp.status_code == 201
        job_id = create_resp.json()["job_id"]

        response = client.get(f"/api/v1/jobs/{job_id}/clips")
        assert response.status_code == 200
        data = response.json()
        assert "video_id" in data
        assert "clips" in data
        assert "total" in data
        assert data["video_id"] == job_id

    def test_list_clips_with_min_score(self, client: TestClient):
        create_resp = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/score_test",
        })
        job_id = create_resp.json()["job_id"]

        response = client.get(
            f"/api/v1/jobs/{job_id}/clips?min_score=0.5"
        )
        assert response.status_code == 200
