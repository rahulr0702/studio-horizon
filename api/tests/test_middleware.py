"""
Tests for API middleware.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.middleware.request_id import RequestIDMiddleware
from api.middleware.timing import TimingMiddleware


class TestRequestIDMiddleware:
    """Verify request ID injection."""

    def test_request_id_added_to_response(self):
        app = FastAPI()
        app.add_middleware(RequestIDMiddleware)

        @app.get("/test")
        async def test_endpoint():
            return {"ok": True}

        with TestClient(app) as client:
            response = client.get("/test")
            assert "X-Request-ID" in response.headers
            assert len(response.headers["X-Request-ID"]) > 0

    def test_request_id_preserves_incoming(self):
        app = FastAPI()
        app.add_middleware(RequestIDMiddleware)

        @app.get("/test")
        async def test_endpoint():
            return {"ok": True}

        with TestClient(app) as client:
            response = client.get(
                "/test", headers={"X-Request-ID": "custom-id-123"}
            )
            assert response.headers["X-Request-ID"] == "custom-id-123"


class TestTimingMiddleware:
    """Verify timing header injection."""

    def test_duration_header_added(self):
        app = FastAPI()
        app.add_middleware(TimingMiddleware)

        @app.get("/test")
        async def test_endpoint():
            return {"ok": True}

        with TestClient(app) as client:
            response = client.get("/test")
            assert "X-Duration-MS" in response.headers
            duration = float(response.headers["X-Duration-MS"])
            assert duration >= 0.0
