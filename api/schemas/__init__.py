"""
api/schemas/__init__.py

Pydantic v2 request/response schemas for the STUDIO-Horizon API.

All schemas use Pydantic v2 validation with strict type checking.
Responses follow a consistent envelope pattern:
  {
    "data": {...},
    "meta": {"request_id": "...", "duration_ms": 123.4}
  }
"""

from __future__ import annotations

from .health import (
    HealthResponse,
    ReadinessResponse,
    LivenessResponse,
    HealthStatus,
)
from .jobs import (
    JobCreateRequest,
    JobCreateResponse,
    JobStatusResponse,
    JobListResponse,
    JobListQuery,
    JobState,
)
from .clips import (
    ClipCandidateResponse,
    ClipListResponse,
    ClipListQuery,
)
from .pagination import PaginatedResponse, PaginationParams

__all__ = [
    "HealthResponse",
    "ReadinessResponse",
    "LivenessResponse",
    "HealthStatus",
    "JobCreateRequest",
    "JobCreateResponse",
    "JobStatusResponse",
    "JobListResponse",
    "JobListQuery",
    "JobState",
    "ClipCandidateResponse",
    "ClipListResponse",
    "ClipListQuery",
    "PaginatedResponse",
    "PaginationParams",
]
