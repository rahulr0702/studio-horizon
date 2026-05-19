"""
api/schemas/pagination.py

Generic pagination schemas for list endpoints.

Provides reusable:
  - PaginatedResponse — generic wrapper for paginated list results
  - PaginationParams — query parameter parsing
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


class PaginationParams(BaseModel):
    """Query parameters for paginated endpoints."""

    limit: int = Field(50, ge=1, le=500, description="Items per page")
    offset: int = Field(0, ge=0, description="Offset from start")


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic paginated response wrapper."""

    items: list[T] = Field(default_factory=list)
    total: int = Field(0, description="Total items matching query")
    limit: int = Field(50, description="Items per page")
    offset: int = Field(0, description="Current offset")
    has_more: bool = Field(False, description="Whether more items exist")
