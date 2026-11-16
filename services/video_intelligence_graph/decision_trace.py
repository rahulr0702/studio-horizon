"""Decision trace contracts for the production V2 selection chain.

The trace is stored as a dedicated VIG graph layer (``decision_trace``). It
contains references to the persisted decision layers plus compact, explicit
evidence for each production clip. It never copies whole graph layers and it
never invents a missing downstream result.

The trace's ``candidate_id`` is the same value as the production
``ClipCandidateRecord.clip_id``. That is the only join key used here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field


class LayerReference(BaseModel):
    """A reference to one persisted graph layer snapshot."""

    layer_name: str
    schema_version: int = Field(default=1, ge=1)
    generated_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class SelectionTrace(BaseModel):
    """Compact portfolio-selection evidence for one candidate."""

    selection_order: int = Field(default=0, ge=0)
    rank: int = Field(default=0, ge=0)
    composite_score: float = Field(default=0.0, ge=0.0, le=1.0)
    selection_reason: str = ""
    selection_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    constraint_checks: list[str] = Field(default_factory=list)


class RefinementTrace(BaseModel):
    """Final refined boundaries used by the production clip record."""

    original_start: float = Field(default=0.0, ge=0.0)
    original_end: float = Field(default=0.0, ge=0.0)
    refined_start: float = Field(default=0.0, ge=0.0)
    refined_end: float = Field(default=0.0, ge=0.0)
    adjustment_direction: str = "none"
    adjustment_reason: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    policy_corrections: list[str] = Field(default_factory=list)
    speech_boundary: dict[str, Any] = Field(default_factory=dict)


class ProductionClipTrace(BaseModel):
    """The production clip record linked to this decision path."""

    clip_id: str
    rank: int = Field(default=0, ge=0)
    start_time: float = Field(default=0.0, ge=0.0)
    end_time: float = Field(default=0.0, ge=0.0)
    duration_seconds: float = Field(default=0.0, ge=0.0)


class RenderingTrace(BaseModel):
    """Rendering result for one candidate, when available."""

    output_path: Optional[str] = None
    output_size_bytes: int = Field(default=0, ge=0)
    output_duration: float = Field(default=0.0, ge=0.0)
    success: bool = False
    error: Optional[str] = None
    encoding_profile: Optional[str] = None
    caption_timing_source: str = "none"
    caption_event_count: int = Field(default=0, ge=0)
    caption_warnings: list[str] = Field(default_factory=list)


class ExportTrace(BaseModel):
    """Optional export link. Export is not required for a traced render."""

    export_id: Optional[str] = None
    file_path: Optional[str] = None


class CandidateDecisionTrace(BaseModel):
    """Full trace for one production candidate."""

    candidate_id: str
    trace_schema_version: int = Field(default=1, ge=1)
    layer_refs: dict[str, LayerReference] = Field(default_factory=dict)
    selection: Optional[SelectionTrace] = None
    refinement: Optional[RefinementTrace] = None
    production: Optional[ProductionClipTrace] = None
    rendering: Optional[RenderingTrace] = None
    export: Optional[ExportTrace] = None
    warnings: list[str] = Field(default_factory=list)


class DecisionTraceLayer(BaseModel):
    """Persisted decision trace for a whole video."""

    schema_version: int = Field(default=1, ge=1)
    video_id: str
    selection_source: str = "v2"
    policy: dict[str, Any] = Field(default_factory=dict)
    traces: list[CandidateDecisionTrace] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


def apply_rendering_to_trace(
    trace: DecisionTraceLayer,
    *,
    rendering_ref: LayerReference,
    rendered_by_id: dict[str, RenderingTrace],
) -> DecisionTraceLayer:
    """Return a copy of ``trace`` with rendering evidence attached.

    Candidates without a rendering result keep ``rendering=None`` and receive
    an explicit warning. No output path or success flag is fabricated.
    """
    updated_traces: list[CandidateDecisionTrace] = []
    seen: set[str] = set()
    for candidate in trace.traces:
        rendered = rendered_by_id.get(candidate.candidate_id)
        warnings = list(candidate.warnings)
        if rendered is None:
            warnings.append(
                "No rendering result was persisted for this candidate."
            )
        else:
            seen.add(candidate.candidate_id)
        refs = dict(candidate.layer_refs)
        refs["rendering"] = rendering_ref
        updated_traces.append(
            candidate.model_copy(
                update={
                    "rendering": rendered,
                    "layer_refs": refs,
                    "warnings": warnings,
                }
            )
        )

    layer_warnings = list(trace.warnings)
    for candidate_id in sorted(set(rendered_by_id) - seen):
        layer_warnings.append(
            f"Rendered clip {candidate_id} has no candidate decision trace."
        )

    return trace.model_copy(
        update={"traces": updated_traces, "warnings": layer_warnings}
    )
