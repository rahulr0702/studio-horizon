"""
Tests for artifact retrieval endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestArtifactEndpoints:
    """Verify artifact listing endpoints."""

    def test_list_artifacts_nonexistent_job(self, client: TestClient):
        response = client.get("/api/v1/jobs/nonexistent/artifacts")
        assert response.status_code == 404

    def test_list_artifacts_response_structure(self, client: TestClient):
        create_resp = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/artifact_test",
        })
        assert create_resp.status_code == 201
        job_id = create_resp.json()["job_id"]

        response = client.get(f"/api/v1/jobs/{job_id}/artifacts")
        assert response.status_code == 200
        data = response.json()
        assert "video_id" in data
        assert "artifacts" in data
        assert "total" in data
        assert "total_size_bytes" in data
        assert data["video_id"] == job_id

    def test_artifact_items_have_required_fields(self, client: TestClient):
        create_resp = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/struct_test",
        })
        job_id = create_resp.json()["job_id"]

        response = client.get(f"/api/v1/jobs/{job_id}/artifacts")
        data = response.json()
        for artifact in data["artifacts"]:
            assert "artifact_id" in artifact
            assert "artifact_type" in artifact
            assert "file_path" in artifact
