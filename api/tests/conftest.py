"""
api/tests/conftest.py

Test fixtures for the API module.
"""

from __future__ import annotations

from typing import Any, Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture
def app() -> FastAPI:
    """Create a fresh FastAPI app instance for testing."""
    return create_app()


@pytest.fixture
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """Create a test client for the FastAPI app."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def sample_health_response() -> dict[str, Any]:
    return {
        "status": "healthy",
        "version": "1.0.0",
    }
