"""B2 stage 6: the frontend's test fixtures must match the real API contract.

The React tests render the account and usage pages from JSON fixtures in
``frontend/src/test/fixtures``. These checks keep those fixtures honest: they
must validate against the real response models and have exactly the shape the
live endpoints return, so a backend change cannot silently leave the
frontend tests exercising a stale schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.schemas.auth import UserResponse
from api.schemas.usage import UsageResponse
from api.security import CLIENT_HEADER

FIXTURES = Path(__file__).resolve().parents[2] / "frontend" / "src" / "test" / "fixtures"
FRONTEND_API = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "api.js"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _shape(value):
    """Nested key structure (dict keys only), ignoring the values."""
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in value.items()}
    return None


@pytest.mark.parametrize("name", ["usage.json", "usage_zero.json"])
def test_usage_fixtures_validate_against_the_response_model(name):
    UsageResponse.model_validate(_load(name))


def test_me_fixture_validates_against_the_response_model():
    UserResponse.model_validate(_load("me.json"))


def test_usage_fixture_has_the_live_endpoint_shape(client):
    live = client.get("/api/v1/me/usage")
    assert live.status_code == 200
    assert _shape(_load("usage.json")) == _shape(live.json())


def test_me_fixture_has_the_live_endpoint_shape(client):
    live = client.get("/api/v1/auth/me")
    assert live.status_code == 200
    assert set(_load("me.json")) == set(live.json())


def test_frontend_sends_the_header_the_csrf_guard_requires():
    source = FRONTEND_API.read_text(encoding="utf-8")
    assert f'"{CLIENT_HEADER}": "web"' in source
