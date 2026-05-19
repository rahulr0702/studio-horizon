"""
api/versioning.py

API versioning utilities for STUDIO-Horizon.

Provides:
  - API prefix constants
  - Version-aware router factory
  - Future: version negotiation via Accept header
"""

from __future__ import annotations

from fastapi import APIRouter

# Current API version prefix
API_V1_PREFIX = "/api/v1"


def v1_router(*args, **kwargs) -> APIRouter:
    """
    Create an APIRouter pre-fixed with /api/v1.

    Usage:
        router = v1_router()
        @router.get("/jobs")
        async def list_jobs(): ...

    This mounts at /api/v1/jobs.
    """
    kwargs.setdefault("prefix", API_V1_PREFIX)
    return APIRouter(*args, **kwargs)


def versioned_router(version: str = "v1", *args, **kwargs) -> APIRouter:
    """
    Create a versioned APIRouter for a specific API version.

    Args:
        version: API version string (e.g., "v1", "v2").

    Usage:
        router = versioned_router("v2")
        @router.get("/jobs")
        async def list_jobs(): ...

    This mounts at /api/v2/jobs.
    """
    kwargs.setdefault("prefix", f"/api/{version}")
    return APIRouter(*args, **kwargs)
