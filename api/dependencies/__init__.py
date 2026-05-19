"""
api/dependencies/__init__.py

FastAPI dependency injection module.

Provides reusable dependencies for:
  - Config injection
  - Repository (database) injection
  - Job tracker injection
  - Fingerprinter injection
  - Artifact manager injection
  - Pagination parsing

Dependencies are async-compatible and use FastAPI's Depends().
"""

from __future__ import annotations

from .config import get_config, get_db_engine
from .repository import get_repository, get_job_tracker
from .fingerprint import get_fingerprinter
from .pagination import get_pagination_params

__all__ = [
    "get_config",
    "get_db_engine",
    "get_repository",
    "get_job_tracker",
    "get_fingerprinter",
    "get_pagination_params",
]
