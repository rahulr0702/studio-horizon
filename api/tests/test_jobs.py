"""
Tests for job submission and status endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestJobEndpoints:
    """Verify job CRUD endpoints."""

    def test_submit_youtube_job(self, client: TestClient):
        response = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/test123",
        })
        assert response.status_code == 201
        data = response.json()
        assert "job_id" in data
        assert data["status"] == "queued"
        assert "api_url" in data

    def test_submit_youtube_without_url(self, client: TestClient):
        response = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
        })
        assert response.status_code == 422

    def test_submit_local_job_disabled_by_default(self, client: TestClient):
        # Server-path submission is an arbitrary-file-read primitive and must
        # be refused unless an operator explicitly enables it.
        response = client.post("/api/v1/jobs", json={
            "source_type": "local",
            "local_file_path": "/tmp/test.mp4",
        })
        assert response.status_code == 403
        assert "Upload the video" in response.text

    def test_submit_invalid_source_type(self, client: TestClient):
        response = client.post("/api/v1/jobs", json={
            "source_type": "invalid",
        })
        assert response.status_code == 422

    def test_submit_youtube_with_extract_audio(self, client: TestClient):
        response = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/test123",
            "extract_audio": False,
        })
        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "queued"

    def test_get_job_not_found(self, client: TestClient):
        response = client.get("/api/v1/jobs/nonexistent_video_id")
        assert response.status_code == 404

    def test_list_jobs(self, client: TestClient):
        response = client.get("/api/v1/jobs")
        assert response.status_code == 200
        data = response.json()
        assert "jobs" in data
        assert "total" in data

    def test_list_jobs_with_limit(self, client: TestClient):
        response = client.get("/api/v1/jobs?limit=10")
        assert response.status_code == 200
        data = response.json()
        assert data["limit"] == 10

    def test_list_jobs_with_status_filter(self, client: TestClient):
        response = client.get("/api/v1/jobs?status=queued")
        assert response.status_code == 200

    def test_cancel_nonexistent_job(self, client: TestClient):
        response = client.delete("/api/v1/jobs/nonexistent")
        # May be 404 or 204 depending on implementation
        assert response.status_code in (404, 409, 204)

    def test_job_status_response_structure(self, client: TestClient):
        # Create a job first
        create_resp = client.post("/api/v1/jobs", json={
            "source_type": "youtube",
            "source_url": "https://youtu.be/status_test",
        })
        assert create_resp.status_code == 201
        job_id = create_resp.json()["job_id"]

        # Get status
        response = client.get(f"/api/v1/jobs/{job_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["video_id"] == job_id
        assert "status" in data
        assert "source_type" in data
