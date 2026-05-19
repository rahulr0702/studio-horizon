"""
api/dependencies/repository.py

Repository dependency injection.

Provides FastAPI-compatible dependencies for:
  - Database repository (CRUD operations)
  - Job tracker (job lifecycle management)
"""

from __future__ import annotations

from infrastructure.database.repository import Repository, default_repository
from infrastructure.lifecycle.job_tracker import JobTracker, default_job_tracker


def get_repository() -> Repository:
    """Dependency: inject database repository."""
    return default_repository


def get_job_tracker() -> JobTracker:
    """Dependency: inject job lifecycle tracker."""
    return default_job_tracker
