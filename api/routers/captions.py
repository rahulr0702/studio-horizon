"""Editable caption documents and project caption style.

Clip state lives in ``edits_json["captions"]`` = {version, document,
style_overrides}; the project style in the job's ``config_json``
(``caption_project_style``, ``caption_project_version``). Every write is a
compare-and-set on the stored JSON, so two tabs or an autosave racing a
manual save get a 409 instead of silently overwriting each other.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Literal, Optional

from fastapi import Depends, HTTPException
from pydantic import BaseModel, Field

from api.dependencies.ownership import get_owned_clip, get_owned_job
from api.versioning import v1_router
from infrastructure.config import default_infra_config as cfg
from infrastructure.database.repository import default_repository
from services.caption_engine.model import (
    FONTS, PRESETS, SAFE_ZONES, build_document, deep_merge, effective_style,
    captions_off, overridden_keys, rebase_document, regroup, validate_document, validate_style_patch,
    with_creation_preset,
)
from services.video_intelligence_graph.service import VideoIntelligenceGraphService

captions_router = v1_router(tags=["Captions"])


class CaptionSave(BaseModel):
    version: int = Field(ge=0, description="Version this edit was based on")
    document: Optional[dict[str, Any]] = None
    style_overrides: Optional[dict[str, Any]] = None


class StylePatch(BaseModel):
    patch: dict[str, Any]
    scope: Literal["clip", "selected", "project"]
    clip_ids: list[str] = Field(default_factory=list, max_length=200)
    apply_to_customised: bool = Field(
        False, description="project scope: also remove these settings from clips that override them"
    )
    project_version: Optional[int] = Field(None, description="Required for project scope")


def _json(raw: Optional[str]) -> dict:
    try:
        value = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        value = {}
    return value if isinstance(value, dict) else {}


def _words(video_id: str) -> list[Any]:
    transcript = VideoIntelligenceGraphService(repo=default_repository).load_transcript(video_id)
    return [w for s in (getattr(transcript, "segments", None) or []) for w in (s.words or [])]


def _project(job: Any) -> tuple[dict, int]:
    config = _json(job.config_json)
    return dict(config.get("caption_project_style") or {}), int(config.get("caption_project_version") or 0)


def _state(record: Any, job: Any) -> dict:
    """Current caption state; builds (does not save) a document on first open."""
    captions = _json(record.edits_json).get("captions") or {}
    project, project_version = _project(job)
    style_name = record.caption_style or cfg.DEFAULT_CAPTION_STYLE
    project = with_creation_preset(project, style_name)  # same base as the renderer
    overrides = captions.get("style_overrides") or {}
    style = effective_style(project, overrides)
    doc = copy.deepcopy(captions.get("document"))
    if doc is None:
        doc = build_document(_words(record.video_id), record.start_time, record.end_time, style["grouping"])
        regroup(doc, style["grouping"], style["max_chars"])
    else:
        rebase_document(doc, _words(record.video_id), record.start_time, record.end_time, style["max_chars"])
    if doc.get("grouping") != style["grouping"]:  # same rule as the renderer, so preview == export
        regroup(doc, style["grouping"], style["max_chars"])
    return {
        "clip_id": record.clip_id, "version": int(captions.get("version") or 0), "document": doc,
        "style_overrides": overrides, "overridden": sorted(overridden_keys(overrides)),
        "project_style": project, "project_version": project_version, "effective_style": style,
        "profile": record.profile or "tiktok", "captions_enabled": not captions_off(style_name),
    }


def _save_clip(record: Any, mutate) -> dict:
    """Apply ``mutate(captions)`` with compare-and-set; 409 if someone saved first."""
    expected = record.edits_json
    edits = _json(expected)
    captions = copy.deepcopy(edits.get("captions") or {})
    mutate(captions)
    captions["version"] = int(captions.get("version") or 0) + 1
    edits["captions"] = captions
    edits["edited"] = True
    if not default_repository.update_clip_edits_if(record.clip_id, expected, edits):
        raise HTTPException(status_code=409, detail="Captions were changed elsewhere; reload and try again.")
    return captions


@captions_router.get("/captions/options", summary="Presets, fonts and safe zones")
async def caption_options() -> dict:
    fonts: dict[str, list[dict]] = {}
    for (family, weight), (_, _, file) in sorted(FONTS.items()):
        fonts.setdefault(family, []).append({"weight": weight, "file": file})
    return {"presets": PRESETS, "fonts": fonts, "safe_zones": SAFE_ZONES}


@captions_router.get("/clips/{clip_id}/captions", summary="Editable caption document")
async def get_captions(clip_id: str, record: Any = Depends(get_owned_clip)) -> dict:
    job = default_repository.get_job(record.video_id)
    return _state(record, job)


@captions_router.put("/clips/{clip_id}/captions", summary="Save caption document and/or clip style")
async def save_captions(clip_id: str, body: CaptionSave, record: Any = Depends(get_owned_clip)) -> dict:
    current = int((_json(record.edits_json).get("captions") or {}).get("version") or 0)
    if body.version != current:
        raise HTTPException(status_code=409, detail="Captions were changed elsewhere; reload and try again.")
    try:
        if body.document is not None:
            validate_document(body.document)
        if body.style_overrides is not None:
            validate_style_patch(body.style_overrides)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    def mutate(captions: dict) -> None:
        if body.document is not None:
            doc = copy.deepcopy(body.document)
            doc.setdefault("clip_start", round(record.start_time, 3))
            doc.setdefault("clip_end", round(record.end_time, 3))
            captions["document"] = doc
        if body.style_overrides is not None:
            captions["style_overrides"] = body.style_overrides

    _save_clip(record, mutate)
    return _state(default_repository.get_clip(clip_id), default_repository.get_job(record.video_id))


@captions_router.post("/clips/{clip_id}/captions/reset-style", summary="Use the project caption style again")
async def reset_clip_style(clip_id: str, record: Any = Depends(get_owned_clip)) -> dict:
    _save_clip(record, lambda captions: captions.update(style_overrides={}))
    return _state(default_repository.get_clip(clip_id), default_repository.get_job(record.video_id))


def _strip(overrides: dict, patch: dict) -> dict:
    """Remove the keys set by ``patch`` from ``overrides`` (for apply-to-customised)."""
    out = copy.deepcopy(overrides)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _strip(out[key], value)
            if not out[key]:
                out.pop(key)
        else:
            out.pop(key, None)
    return out


@captions_router.patch("/jobs/{video_id}/caption-style", summary="Apply caption style to a clip, selected clips or the project")
async def patch_caption_style(video_id: str, body: StylePatch, job: Any = Depends(get_owned_job)) -> dict:
    try:
        validate_style_patch(body.patch)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    clips = {c.clip_id: c for c in default_repository.get_clip_candidates(video_id)}
    # A preset sets many settings at once; clips with their own value for any
    # of them keep it (and are reported), exactly like a single-setting change.
    covered = deep_merge(PRESETS[body.patch["preset"]], body.patch) if body.patch.get("preset") in PRESETS else body.patch
    patch_keys = overridden_keys(covered)
    updated: list[str] = []

    if body.scope == "project":
        project, version = _project(job)
        if body.project_version is None or body.project_version != version:
            raise HTTPException(status_code=409, detail="Project caption style changed elsewhere; reload.")
        config = _json(job.config_json)
        config["caption_project_style"] = deep_merge(project, body.patch)
        config["caption_project_version"] = version + 1
        if not default_repository.update_job_if_config(video_id, job.config_json, config=config):
            raise HTTPException(status_code=409, detail="Project caption style changed elsewhere; reload.")
        targets = list(clips) if body.apply_to_customised else []
        for clip_id in targets:
            if patch_keys & overridden_keys((_json(clips[clip_id].edits_json).get("captions") or {}).get("style_overrides")):
                _save_clip(clips[clip_id], lambda c: c.update(style_overrides=_strip(c.get("style_overrides") or {}, covered)))
                updated.append(clip_id)
        # every clip without its own value for these settings now renders differently
        for clip_id, record in clips.items():
            if clip_id not in updated:
                edits = _json(record.edits_json)
                default_repository.update_clip_edits_if(clip_id, record.edits_json, edits)
    else:
        ids = body.clip_ids if body.scope == "selected" else body.clip_ids[:1]
        if not ids or any(i not in clips for i in ids):
            raise HTTPException(status_code=422, detail="clip_ids must list clips of this project")
        for clip_id in ids:
            _save_clip(clips[clip_id], lambda c: c.update(style_overrides=deep_merge(c.get("style_overrides") or {}, body.patch)))
            updated.append(clip_id)

    fresh_job = default_repository.get_job(video_id)
    project, version = _project(fresh_job)
    keeping_own = sorted(
        cid for cid, rec in ((c.clip_id, c) for c in default_repository.get_clip_candidates(video_id))
        if patch_keys & overridden_keys((_json(rec.edits_json).get("captions") or {}).get("style_overrides"))
    )
    return {"scope": body.scope, "updated_clips": updated, "project_style": project,
            "project_version": version, "clips_keeping_own_value": keeping_own if body.scope == "project" else []}
