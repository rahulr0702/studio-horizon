"""
api/services/__init__.py

Business logic services for the STUDIO-Horizon API.

These services encapsulate non-trivial business operations that
span multiple infrastructure components. They are used by routers
and are testable independently of HTTP.
"""

from __future__ import annotations

from .job_service import JobService, default_job_service
from .submission_service import SubmissionService, default_submission_service
from .artifact_service import ArtifactService, default_artifact_service

__all__ = [
    "JobService",
    "default_job_service",
    "SubmissionService",
    "default_submission_service",
    "ArtifactService",
    "default_artifact_service",
]
