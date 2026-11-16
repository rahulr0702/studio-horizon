"""
infrastructure/database — SQLAlchemy models and data access layer.

``Repository`` and ``default_repository`` are loaded lazily. Building the
default repository opens (and migrates) the configured database, so a plain
``import infrastructure.database.models`` or ``...backup`` must not trigger it.
"""

from __future__ import annotations

from typing import Any

from .models import (
    ArtifactRecord,
    Base,
    CacheEntryRecord,
    ClipCandidateRecord,
    ExportRecord,
    MediaJob,
    UsageEvent,
    User,
    UserSession,
    create_db_engine,
    init_db,
)

__all__ = [
    "ArtifactRecord",
    "Base",
    "CacheEntryRecord",
    "ClipCandidateRecord",
    "ExportRecord",
    "MediaJob",
    "UsageEvent",
    "User",
    "UserSession",
    "create_db_engine",
    "init_db",
    "Repository",
    "default_repository",
]


def __getattr__(name: str) -> Any:
    if name in ("Repository", "default_repository"):
        from . import repository

        return getattr(repository, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
