"""
orchestration/tests/conftest.py

Test fixtures for the orchestration module.
"""

from __future__ import annotations

from typing import Any

import pytest


@pytest.fixture
def sample_video_id() -> str:
    return "abc123def456ghi789jkl"


@pytest.fixture
def sample_task_result() -> dict[str, Any]:
    return {
        "success": True,
        "video_id": "abc123def456ghi789jkl",
        "duration_ms": 1234.5,
        "error": None,
    }
