"""
Tests for health check endpoints.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestHealthEndpoints:
    """Verify health, readiness, and liveness probes."""

    def test_liveness(self, client: TestClient):
        response = client.get("/api/v1/health/live")
        assert response.status_code == 200
        data = response.json()
        assert data["alive"] is True

    def test_readiness(self, client: TestClient):
        response = client.get("/api/v1/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert "ready" in data
        assert "checks" in data

    def test_health(self, client: TestClient):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("healthy", "degraded", "unhealthy")
        assert "components" in data
        assert "version" in data
        assert "timestamp" in data

    def test_health_response_structure(self, client: TestClient):
        response = client.get("/api/v1/health")
        data = response.json()
        assert "database" in data["components"]
        assert "storage" in data["components"]

    def test_liveness_response_type(self, client: TestClient):
        response = client.get("/api/v1/health/live")
        assert response.headers["content-type"] == "application/json"
