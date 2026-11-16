"""Ownership dependencies for job, clip and artifact routes.

Every owner-scoped route resolves its resource through one of these, so the
check cannot be forgotten in an individual handler:

* ``get_owned_job``  — the job must have ``owner_id == current user``.
* ``get_owned_clip`` — the clip is looked up joined to its PARENT JOB and the
  job's owner is checked. The clip's own ``video_id`` decides the parent;
  no path parameter can point a clip at a different job.

A missing resource, another user's resource and an unclaimed legacy
(``owner_id IS NULL``) resource all produce the same 404, so IDs of other
users' projects cannot be confirmed by probing.

These are sync functions: FastAPI runs the database lookups in its thread
pool rather than on the event loop.
"""

from __future__ import annotations

from fastapi import Depends, HTTPException, status

from api.dependencies.auth import get_current_user
from infrastructure.database.models import ClipCandidateRecord, MediaJob, User
from infrastructure.database.repository import default_repository


def _not_found(kind: str, identifier: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"{kind} {identifier} not found",
    )


_MAX_ID_LENGTH = 128


def _plausible_id(value: str) -> bool:
    """Reject IDs no row can have before they reach the database.

    PostgreSQL refuses NUL bytes in text (raising, i.e. HTTP 500); such IDs
    must look exactly like any other unknown ID: a 404.
    """
    return (
        0 < len(value) <= _MAX_ID_LENGTH
        and all(ch.isprintable() and not ch.isspace() for ch in value)
    )


def get_owned_job(video_id: str, user: User = Depends(get_current_user)) -> MediaJob:
    if not _plausible_id(video_id):
        raise _not_found("Job", "")
    job = default_repository.get_owned_job(video_id, user.id)
    if job is None:
        raise _not_found("Job", video_id)
    return job


def get_owned_clip(
    clip_id: str, user: User = Depends(get_current_user)
) -> ClipCandidateRecord:
    if not _plausible_id(clip_id):
        raise _not_found("Clip", "")
    clip = default_repository.get_owned_clip(clip_id, user.id)
    if clip is None:
        raise _not_found("Clip", clip_id)
    return clip
