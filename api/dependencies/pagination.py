"""
api/dependencies/pagination.py

Pagination parameter parsing.

Provides reusable FastAPI dependency for parsing pagination
query parameters (limit, offset) with sensible defaults.
"""

from __future__ import annotations

from fastapi import Query

from api.schemas.pagination import PaginationParams


async def get_pagination_params(
    limit: int = Query(50, ge=1, le=500, description="Items per page"),
    offset: int = Query(0, ge=0, description="Offset from start"),
) -> PaginationParams:
    """Dependency: parse pagination query parameters."""
    return PaginationParams(limit=limit, offset=offset)
