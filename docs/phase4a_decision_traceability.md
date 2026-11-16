# Phase 4A — Decision Traceability Plan

Status: **plan only**. Phase 4A does not wire V2 production selection or
rendering, does not backfill existing rows, and does not run a destructive
migration.

## 1. What already exists

The current persistence model already contains stable join keys:

| Object | Stable key | Evidence |
|---|---|---|
| `ClipCandidateRecord` | `clip_id` | `infrastructure/database/models.py` |
| `SelectedCandidate` | `candidate_id` + `video_id` | `services/portfolio_selection/models.py` |
| `RefinedClip` | `candidate_id` + `video_id` | `services/boundary_refinement/models.py` |
| `RenderedClip` | `candidate_id` + `video_id` | `services/rendering_engine/models.py` |
| `ExportRecord` | `clip_id` | `infrastructure/database/models.py` |
| VIG decision layers | `(video_id, layer_name)` | `graph_layer_records` / `Repository.save_graph_layer` |

`ClipCandidateRecord` also has `ranking_metadata` and `reasons` JSON columns.
`graph_layer_records` already stores arbitrary named layers as JSON, keyed by
`(video_id, layer_name)`, with a schema version, producer, consumer, and
population stage.

Phase 4A adds typed save/load support for the three previously unwired graph
layers:

- `VideoIntelligenceGraphService.save_portfolio_selection` /
  `load_portfolio_selection`
- `save_boundary_refinement` / `load_boundary_refinement`
- `save_rendering` / `load_rendering`

`load_all()` now assembles all three, and the round-trip test verifies that the
same `candidate_id` survives from `SelectedCandidate` to `RefinedClip` to
`RenderedClip`.

## 2. Why `ranking_metadata` is not the safe trace store

It is tempting to put a nested trace under
`ClipCandidateRecord.ranking_metadata["decision_trace"]`. That is **not safe**
without another change:

- `services/video_intelligence_graph/compat.py::from_v1_dict` maps
  `ranking_metadata` directly into `ClipCandidateV2.signals`.
- `ClipCandidateV2.signals` is typed `dict[str, float]`.
- A nested object or list would therefore fail V1→V2 conversion or be
  silently rejected by validation.

A no-migration trace must not reuse `ranking_metadata` as an untyped bag unless
`from_v1_dict` is also changed to filter non-numeric keys. That is a second
contract change, so it is not the smallest safe path. The regression test
`test_nested_ranking_metadata_is_not_a_valid_signal_store` documents this
constraint.

## 3. Recommended path: a dedicated `decision_trace` graph layer (no SQL migration)

Use the existing `graph_layer_records` table. Add one logical layer type:

```python
# services/video_intelligence_graph/versioning.py
class GraphLayerType(str, Enum):
    ...
    DECISION_TRACE = "decision_trace"

LATEST_SCHEMA_VERSIONS[GraphLayerType.DECISION_TRACE] = 1
```

No `ALTER TABLE` is required: `graph_layer_records.layer_name` is already a
string and `Repository.save_graph_layer` already accepts any layer name.

### Proposed layer model (Phase 4B)

```python
class CandidateDecisionTrace(BaseModel):
    candidate_id: str
    trace_schema_version: int = 1
    layer_refs: dict[str, LayerReference] = Field(default_factory=dict)
    selection: Optional[SelectionTrace] = None
    refinement: Optional[RefinementTrace] = None
    rendering: Optional[RenderingTrace] = None
    export: Optional[ExportTrace] = None
    warnings: list[str] = Field(default_factory=list)


class DecisionTraceLayer(BaseModel):
    schema_version: int = 1
    video_id: str
    traces: list[CandidateDecisionTrace] = Field(default_factory=list)
    generated_at: datetime
```

`LayerReference` stores `layer_name`, `schema_version`, and the persisted
`updated_at`/`generated_at` timestamp. The trace stores references and compact
decision evidence, not full copies of the graph layers.

### Write path

After ranking, portfolio selection, boundary refinement, and rendering have
persisted their layers, build one `DecisionTraceLayer` and save it once:

```python
service.save_graph_layer(
    video_id=video_id,
    layer_name=GraphLayerType.DECISION_TRACE.value,
    data=trace.model_dump_json(),
    schema_version=trace.schema_version,
    producer="DecisionTraceBuilder",
    consumer="API, analytics, audit tooling",
    population_stage="decision_trace",
)
```

Rules:

1. Use `clip_id` / `candidate_id` as the only candidate join key. Do not
   create a second ID scheme.
2. A missing downstream layer is recorded as `None` plus a warning; never
   invent a candidate ID, boundary, render result, or output path.
3. A layer reference must record which persisted snapshot was used. Re-running
   a stage may replace the layer; do not silently rewrite historical trace
   records without a new trace write.
4. The trace is written after the layers it references, in the same job run.
5. Old videos simply have no `decision_trace` layer. Readers treat that as
   "not traced", not as a failed decision.

### Read path

Add `save_decision_trace` / `load_decision_trace` to
`VideoIntelligenceGraphService`. Optionally add an additive
`decision_trace: Optional[DecisionTraceLayer] = None` field to `VideoBrain`
and load it in `load_all()`. That is an additive model change with a safe
default; old serialized brains still load.

The API can expose the trace as an optional field or a separate endpoint. It
must not change existing clip fields.

### Backward compatibility

- No SQL migration and no backfill.
- Existing `graph_layer_records` rows and queries are unchanged.
- Existing `VideoBrain` serialization remains valid because the new field is
  optional.
- V1 `ranking_metadata` stays numeric-only and untouched.
- `ExportRecord.clip_id` remains the export join key; no new export column is
  required.
- A trace layer with an unknown future key is ignored by older readers.

## 4. Optional dedicated column (only if query/index needs justify it)

If the trace must be queried or indexed per candidate, a nullable column is the
next step. This is additive and not destructive.

### SQLite

Add to `_SQLITE_ADDITIVE_COLUMNS` in `infrastructure/database/models.py`:

```python
"clip_candidate_records": {
    # existing entries ...
    "decision_trace_json": "TEXT",
},
```

The existing `_migrate_sqlite()` helper runs:

```sql
ALTER TABLE "clip_candidate_records" ADD COLUMN "decision_trace_json" TEXT
```

### PostgreSQL

```sql
ALTER TABLE clip_candidate_records
    ADD COLUMN IF NOT EXISTS decision_trace_json JSONB;
```

### ORM / repository

- `ClipCandidateRecord.decision_trace_json: Mapped[Optional[str]]`
  (`Text`, nullable) for SQLite compatibility, or JSONB on Postgres.
- Repository read/write helpers accept `None`; existing callers are unchanged.
- No backfill. Existing rows return `None`.
- Do not map this column into `ClipCandidateV2.signals`.

This column is only justified after the graph-layer path is working and a
concrete query/index requirement exists.

## 5. Trace invariants

- `trace_schema_version` is independent of the VIG composite schema version.
- `candidate_id` must equal the `ClipCandidateRecord.clip_id` and the
  `SelectedCandidate`, `RefinedClip`, and `RenderedClip` IDs it references.
- Layer references include the layer name and the layer's schema version.
- Timestamps come from the persisted layer/record, not from report generation.
- Export links are optional; a candidate can be rendered without being
  exported.
- A missing layer is represented explicitly, not fabricated.

## 6. Acceptance tests for Phase 4B

1. **Round-trip:** save all decision layers plus a trace layer, load
   `VideoBrain`, and assert the same candidate ID appears in selection,
   refinement, rendering, and the trace.
2. **No trace layer:** a video with only legacy decision layers loads
   successfully and reports no trace.
3. **Missing layer:** a candidate with no rendering layer produces a trace with
   `rendering=None` and a warning, with no fabricated output path.
4. **ID mismatch:** a mismatch between the candidate record and a layer
   candidate ID is reported as a validation error, not silently joined.
5. **Export join:** an `ExportRecord.clip_id` joins to the trace and is returned
   without duplicating the trace.
6. **Old database:** an old SQLite database with no `decision_trace` layer
   opens, reads, and writes without migration.
7. **Optional column:** if the dedicated column is added, old rows are
   preserved with `decision_trace_json IS NULL`.
8. **API compatibility:** old clients receive existing fields unchanged; the
   trace is additive.

## 7. Explicit non-goals

- No V2 production portfolio selection, boundary refinement, or rendering is
  connected in Phase 4A.
- No production database or media is modified.
- No destructive migration or backfill is performed.
- No new candidate ID scheme is introduced.
- No trace is written into `ranking_metadata`.
