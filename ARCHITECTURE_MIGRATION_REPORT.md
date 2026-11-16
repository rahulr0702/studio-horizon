# Studio Horizon — Architectural Migration Report

## V1 → V2 Clip Intelligence Architecture

---

## 1. Executive Summary

The current codebase is a **well-architected V1 pipeline** with clean separation of concerns, excellent infrastructure (Celery orchestration, observability, storage, repository pattern), and a **functional but simple clip detection engine** that uses text-only sliding-window scoring over transcript segments.

The V2 architecture describes a **9-stage reasoning pipeline** replacing the single clip detection step, plus a cross-cutting intelligence layer (content-type routing, model orchestration, adversarial critique, confidence estimation, evaluation harness, cross-video memory, human-in-the-loop).

**Key finding:** The gap between V1 and V2 is large but bridgeable. The existing infrastructure (Celery tasks, queues, database, repository, storage, observability, API) was designed with future expansion in mind and can accommodate V2 with extension rather than replacement. The clip detection engine (`services/clip_detection_engine/`) is the only module that needs fundamental rewriting — everything else can be reused, extended, or adapted.

**Estimated effort:** 6–9 months for a small team (2–3 backend engineers, 1 ML engineer) to reach a production-ready V2, following the phased migration plan below.

---

## 2. Current Repository Assessment

### 2.1 Strengths

| Area | Assessment |
|------|-----------|
| **Infrastructure layer** | Excellent. `InfrastructureConfig` is comprehensive, environment-driven, with sensible defaults. `PathResolver`, `ArtifactManager`, `Repository`, `StorageLogger` form a robust data layer. |
| **Database models** | Well-designed. `MediaJob`, `ArtifactRecord`, `ClipCandidateRecord`, `CacheEntryRecord` cover current needs with clean relationships. Extensible via new SQLAlchemy models. |
| **Celery orchestration** | Excellent. Queue-per-stage isolation, `HorizonTask` base class with automatic retry, job state tracking, observability wiring, idempotency via artifact existence checks. |
| **Rendering engine** | Surprisingly sophisticated. Already has face detection (`MediaPipe`), face tracking, smart framing, crop strategies, subtitle composition (ASS), export profiles (TikTok/YouTube/Instagram/master), FFmpeg filter graph builder. This is well ahead of a typical V1. |
| **Acquisition engine** | Solid. yt-dlp integration with retry logic, classification of error types, URL validation, media normalization, audio extraction, thumbnail generation. Already has the `extractor_args` fix. |
| **Observability** | Comprehensive. Prometheus metrics (`task_duration_seconds`, `http_requests_total`), structured JSON logging, OpenTelemetry wiring, event bus for progress events. |
| **API layer** | Clean FastAPI with dependency injection, versioned routers, Pydantic v2 schemas, middleware for request ID, timing, error handling. |
| **Transcription engine** | Faster Whisper with word-level timestamps, SRT/VTT/JSON output — the foundation Stage 1 needs. |

### 2.2 Weaknesses

| Area | Assessment |
|------|-----------|
| **Clip detection engine** | The weakest module. Single-pass text-only sliding-window scoring. No multimodal signals (vision, prosody, audio events). No structural analysis (topics, narrative units). No boundary refinement. No semantic deduplication (only timestamp-overlap). Top-N cutoff selection. Single opaque engagement score. |
| **No evaluation harness** | No golden dataset, no regression testing for clip quality, no shadow-mode comparisons between pipeline versions. Every prompt/weight change is currently a leap of faith. |
| **No configuration management for tunable parameters** | Config values are scattered across `InfrastructureConfig`, `AcquisitionConfig`, `ClipDetectionConfig`, and individual service configs. No centralized tuning service or dashboard. |
| **No multi-tenancy support** | Single-user architecture. No creator/channel model, no per-creator tuning. |
| **Test coverage** | Minimal. Some unit tests exist (`orchestration/tests/`, `api/tests/`, `infrastructure/tests/`) but no integration tests for the full pipeline, no golden dataset for clip quality. |

### 2.3 Current Pipeline Data Flow

```
User URL
    │
    ▼
API: POST /api/v1/jobs
    │  (fingerprint URL → create job → dispatch Celery task)
    ▼
Worker: acquisition task
    │  download → validate → normalize → extract audio → generate thumbnail
    ▼
Worker: normalization task
    │  (idempotency check → run NormalizationPipeline)
    ▼
Worker: transcription task
    │  (idempotency check → run faster-whisper → output JSON/SRT/VTT)
    ▼
Worker: clip_detection task
    │  (single-pass text scoring → rank → top-N selection)
    ▼
Worker: rendering task
    │  (face detection → smart framing → subtitle overlay → encode)
    ▼
Worker: export task
    │  (package outputs → register artifacts)
    ▼
Complete
```

---

## 3. Architecture vs Current System

### 3.1 High-Level Comparison

| Dimension | V1 Current | V2 Target |
|-----------|-----------|-----------|
| Clip detection stages | 1 (monolithic) | 9 (specialized) |
| Signals used | Text only | Text + prosody + vision + OCR + audio events |
| Scoring | Single opaque score | Layered ensemble with confidence |
| Boundaries | Greedy nearest-sentence snap | Multi-signal search optimization |
| Deduplication | Timestamp-overlap only | Semantic story-fingerprint clustering |
| Selection | Top-N cutoff | Portfolio optimization with rising bar |
| Context check | None | Dedicated context sufficiency evaluator |
| Candidate generation | Sliding window only | 4 strategies (narrative, energy, QA, visual) |
| Content-type awareness | None | Format router → expert rubric routing |
| Cost management | All candidates get full treatment | Tiered cascade (cheap → expensive) |
| Self-critique | None | Adversarial pass on near-finalists |
| Confidence | None | Calibrated per-signal confidence |
| Cross-video memory | None | Creator/channel world model |
| Human review | None | Routing queue for borderline decisions |
| Evaluation harness | None | Golden dataset, shadow mode, drift monitoring |
| Feedback loop | None | Outcome ingestion schema (designed now) |

### 3.2 What Can Be Reused As-Is

| Module | Reason |
|--------|--------|
| **Infrastructure** (`infrastructure/`) | Designed for extension. Config, database, storage, caching, observability all work for V2 with minor additions. |
| **Orchestration** (`orchestration/`) | Queue isolation, `HorizonTask` base, recovery/idempotency all reusable. New task modules can be added. |
| **API layer** (`api/`) | FastAPI app, routers, middleware, schemas all reusable. New routers for V2 endpoints can be added alongside existing ones. |
| **Video acquisition** (`services/video_acquisition/`) | Works. The `extractor_args` fix is already deployed. |
| **Transcription** (`services/transcription_engine/`) | Works. Core input to V2 Stage 1. |
| **Rendering** (`services/video_rendering_engine/`) | Excellent. Face tracking, crop, subtitle, export profiles all reusable. V2's `ClipIntelligencePackage` feeds directly into the existing EditableClip contract. |
| **Database models** | `MediaJob`, `ArtifactRecord`, `CacheEntryRecord` reusable. `ClipCandidateRecord` needs extension. New models for V2 entities. |

### 3.3 What Needs Refactoring

| Module | Refactoring Needed |
|--------|-------------------|
| **`services/clip_detection_engine/`** | Complete rewrite. The current implementation is a single-pass text scorer. V2 requires 9 stages. This module should be refactored into a new package structure (see §6). |
| **`ClipCandidateRecord`** | Needs additional fields for V2: `confidence`, `reasoning_trace`, `critique`, `boundary_hypotheses`, `platform_fit`, `human_review`, `context_action`, `dedup_cluster_id`, `selection_status`, `justification`. |
| **`orchestration/tasks/clip_detection.py`** | The current task is a thin wrapper around `detect_clips_engine()`. Needs to be replaced with a pipeline orchestrator that calls all 9 V2 stages. |
| **`orchestration/celery_app.py`** | Register new queues for V2 stages (structural analysis, scoring, curation). |
| **Config management** | Consolidate scattered configs. Add centralized tuning parameter service/config table. |

### 3.4 What Needs to Be Built

| Component | Architecture Reference |
|-----------|----------------------|
| Content-Type & Format Router | V2 §B.2 |
| Model Orchestration Layer | V2 §B.3 |
| Stage 1: Multimodal Feature Extraction (prosody, scene cuts, OCR, emotion, audio events) | V1 §A.3 |
| Stage 2: Structural Analysis (topics, narrative units, energy curve) | V1 §A.4 |
| Stage 3: Candidate Generation (4 strategies) | V1 §A.5 |
| Stage 4: Boundary Refinement (multi-hypothesis) | V1 §A.6 + V2 §B.5 |
| Stage 5: Context Sufficiency Evaluator | V1 §A.7 |
| Stage 6: Ranking & Scoring (layered ensemble + reasoning-before-scoring + platform-fit) | V1 §A.8 + V2 §B.4 + V2 §B.14 |
| Stage 7: Semantic Deduplication & Diversity | V1 §A.9 |
| Stage 8: Portfolio Curation | V1 §A.10 |
| Stage 9: Clip Intelligence Output Package | V1 §A.11 |
| Adversarial Self-Critique Pass (Tier 3) | V2 §B.6 |
| Confidence & Uncertainty Estimation | V2 §B.7 |
| Human-in-the-Loop Review Queue | V2 §B.8 |
| Evaluation & Observability Harness | V2 §B.9 |
| Cross-Video Memory (Creator World Model) | V2 §B.10 |
| Feedback & Outcome Ingestion Schema | V2 §B.11 |
| Failure-Mode & Degraded-Operation Definitions | V2 §B.12 |

---

## 4. Module-by-Module Gap Analysis

### 4.1 Infrastructure Layer

| Module | Status | Action |
|--------|--------|--------|
| `infrastructure/config.py` | ✅ Already Exists | Extend — add queue names for V2 stages, add tunable parameter service reference |
| `infrastructure/database/models.py` | 🟡 Partially Exists | Extend — new models: `ContentTypeProfile`, `StructuralMapRecord`, `NarrativeUnitRecord`, `CandidateRecord` (replacing/enhancing `ClipCandidateRecord`), `PipelineEvalRun`, `GoldenBenchmarkSet`, `ClipOutcomeEvent`, `CreatorActionEvent`, `CreatorMemory`, `HumanReviewDecision` |
| `infrastructure/database/repository.py` | ✅ Already Exists | Extend — add CRUD for new models |
| `infrastructure/storage/` | ✅ Already Exists | Reuse as-is |
| `infrastructure/cache/` | ✅ Already Exists | Reuse as-is |
| `infrastructure/fingerprint/` | ✅ Already Exists | Reuse as-is |
| `infrastructure/lifecycle/` | ✅ Already Exists | Reuse as-is |
| `infrastructure/observability/` | ✅ Already Exists | Extend — add V2-specific metrics (candidate survival rates, per-signal distributions, confidence calibration) |

### 4.2 Orchestration Layer

| Module | Status | Action |
|--------|--------|--------|
| `orchestration/celery_app.py` | ✅ Already Exists | Extend — register new queues for V2 stages |
| `orchestration/queue/` | ✅ Already Exists | Reuse as-is |
| `orchestration/recovery/` | ✅ Already Exists | Reuse as-is |
| `orchestration/tasks/base.py` | ✅ Already Exists | Reuse as-is |
| `orchestration/tasks/acquisition.py` | ✅ Already Exists | Reuse as-is (with applied fix) |
| `orchestration/tasks/normalization.py` | ✅ Already Exists | Reuse as-is |
| `orchestration/tasks/transcription.py` | ✅ Already Exists | Reuse as-is |
| `orchestration/tasks/clip_detection.py` | ❌ Needs Replacement | Replace with pipeline orchestrator that calls V2 stages; old task is a thin wrapper |
| `orchestration/tasks/rendering.py` | ✅ Already Exists | Reuse as-is (output of V2 feeds it) |
| `orchestration/tasks/export.py` | ✅ Already Exists | Reuse as-is |
| `orchestration/telemetry/` | ✅ Already Exists | Reuse as-is |

### 4.3 Services Layer

| Module | Status | Action |
|--------|--------|--------|
| `services/video_acquisition/` | ✅ Already Exists | Reuse as-is (extractor_args fix deployed) |
| `services/transcription_engine/` | ✅ Already Exists | Reuse as-is (core input to V2 Stage 1) |
| `services/clip_detection_engine/` | ❌ Missing Completely (as V2) | Full rewrite into V2 pipeline structure. The current text-only sliding-window scorer is incompatible with V2. |
| `services/video_rendering_engine/` | ✅ Already Exists | Reuse as-is. Excellent foundation for rendering. |

### 4.4 Clip Detection Engine (Deep Analysis)

**Current state:** The `services/clip_detection_engine/` is a well-structured V1 module with:

- **Scoring analyzers:** `density_analyzer.py`, `keyword_scorer.py`, `pacing_analyzer.py`, `energy_analyzer.py`, `silence_detector.py`, `surprise_detector.py`, `rhetorical_analyzer.py`, `engagement_scorer.py` — all operate on transcript text only (words-per-second, hook phrases, rhetorical patterns)
- **Segmentation:** `clip_generator.py` (sliding window with score-based merging), `timestamp_merger.py`, `overlap_resolver.py` (basic timestamp overlap dedup)
- **Ranking:** `clip_ranker.py`, `viral_score.py` — weighted ensemble of text-based scores
- **Contracts:** `clip_contracts.py` with `ClipCandidate`, `RankedClipCollection`, `ClipDetectionStatus`
- **Pipeline events:** `pipeline_events.py` with EventBus for progress reporting

**V2 changes needed:**

| Current Component | V2 Replacement |
|------------------|----------------|
| `scoring/` (text-only analyzers) | Replaced by V2 Stage 6 (layered ensemble with confidence, reasoning-before-scoring, platform-fit) |
| `segmentation/` (sliding window) | Replaced by V2 Stages 3+4 (candidate generation + boundary refinement) |
| `ranking/` (weighted ensemble) | Replaced by V2 Stage 6 + Stage 8 (scoring + portfolio curation) |
| `clip_generator.py` | Replaced by V2 Stage 3 (4-generation strategies) |
| `overlap_resolver.py` | Replaced by V2 Stage 7 (semantic deduplication) |
| `clip_ranker.py` | Replaced by V2 Stage 6 + Stage 8 |
| `viral_score.py` | Subsumed by V2 Stage 6 outcome-prediction signals |
| `config.py` | Consolidated into centralized tuning parameter service |
| `ClipCandidate` | Extended with confidence, reasoning_trace, critique, boundary_hypotheses, platform_fit, human_review |
| `RankedClipCollection` | Replaced by V2 Stage 9 `ClipIntelligencePackage` |

### 4.5 API Layer

| Module | Status | Action |
|--------|--------|--------|
| `api/routers/health.py` | ✅ Already Exists | Reuse as-is |
| `api/routers/jobs.py` | ✅ Already Exists | Extend — add V2 job parameters |
| `api/routers/clips.py` | 🟡 Partially Exists | Extend — return full V2 `ClipIntelligencePackage` instead of flat clip list |
| `api/routers/artifacts.py` | ✅ Already Exists | Reuse as-is |
| `api/routers/metrics.py` | ✅ Already Exists | Reuse as-is |
| `api/services/` | ✅ Already Exists | Extend — add V2-specific services |
| `api/schemas/` | 🟡 Partially Exists | Extend — add V2 schemas for structural map, candidates with confidence, human review queue |

---

## 5. Migration Strategy

### 5.1 Guiding Principles

1. **Never break the working V1 pipeline.** Every milestone must produce a system that can fall back to V1 behavior.
2. **Independent milestones.** Each milestone produces a working, deployable system.
3. **Backward compatibility.** The API contract (`GET /api/v1/jobs/{id}/clips`) must continue to work throughout the migration.
4. **Parallel run capability.** New pipeline versions should be capable of running in shadow mode alongside V1.
5. **Feature flags.** All V2 behavior should be toggleable via configuration, allowing controlled rollout.
6. **Progressive enhancement.** Each phase adds capability without requiring complete architectural buy-in.

### 5.2 Configuration Strategy

All V2 behavior gated behind a pipeline version flag:

```python
# New config field
PIPELINE_VERSION: str = os.getenv("HORIZON_PIPELINE_VERSION", "v1")  # "v1" or "v2"
```

When `PIPELINE_VERSION=v1`, the system runs exactly as today. When `PIPELINE_VERSION=v2`, the new pipeline orchestrator is used. This allows:
- A/B comparison during development
- Gradual rollout across video types
- Instant rollback by flipping the flag

All tunable V2 parameters live in a new database-backed config table rather than environment variables:

```python
class TuningParameter(Base):
    __tablename__ = "tuning_parameters"
    key: str  # "dedup.similarity_threshold"
    value: str  # "0.85"
    pipeline_version: str  # "v2"
    content_type: str | None  # optional override per content type
```

This enables per-vertical tuning without code changes, as specified in V1 §B.4.

---

## 6. Proposed Repository Structure (V2)

New packages are **added alongside** existing ones. Nothing is moved or deleted until Phase D (after validation).

```
studio-horizon/
├── api/                          ← EXTEND (add V2 endpoints)
├── infrastructure/               ← EXTEND (add new DB models)
├── orchestration/
│   ├── tasks/
│   │   ├── acquisition.py        ← REUSE
│   │   ├── normalization.py      ← REUSE
│   │   ├── transcription.py      ← REUSE
│   │   ├── clip_detection.py     ← REPLACE (pipeline orchestrator)
│   │   ├── rendering.py          ← REUSE
│   │   ├── export.py             ← REUSE
│   │   └── pipeline_v2/          ← NEW (V2 pipeline tasks)
│   │       ├── __init__.py
│   │       ├── structural_analysis.py
│   │       ├── candidate_generation.py
│   │       ├── boundary_refinement.py
│   │       ├── context_sufficiency.py
│   │       ├── scoring.py
│   │       ├── deduplication.py
│   │       ├── curation.py
│   │       └── output_package.py
│   └── pipeline_orchestrator.py  ← NEW (routes to V1 or V2 based on flag)
├── services/
│   ├── video_acquisition/        ← REUSE
│   ├── transcription_engine/     ← REUSE
│   ├── clip_detection_engine/    ← KEEP (fallback for V1 mode)
│   ├── clip_intelligence/        ← NEW (V2 replacement)
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── contracts/
│   │   │   ├── timeline_graph.py    ← V2 Stage 1 output
│   │   │   ├── structural_map.py    ← V2 Stage 2 output
│   │   │   ├── candidate.py         ← V2 Stage 3-8 (enhanced ClipCandidate)
│   │   │   └── output_package.py    ← V2 Stage 9 output
│   │   ├── content_type_router/     ← NEW V2 §B.2
│   │   │   ├── __init__.py
│   │   │   ├── classifier.py
│   │   │   └── profiles.py
│   │   ├── feature_extraction/      ← NEW V2 Stage 1
│   │   │   ├── __init__.py
│   │   │   ├── prosody.py           ← cheap, high-signal
│   │   │   ├── scene_detection.py   ← cheap
│   │   │   ├── audio_events.py      ← cheap
│   │   │   ├── ocr.py               ← moderate cost
│   │   │   ├── visual_embeddings.py ← expensive, adaptive density
│   │   │   └── emotion.py           ← moderate cost
│   │   ├── structural_analysis/     ← NEW V2 Stage 2
│   │   │   ├── __init__.py
│   │   │   ├── topic_segmentation.py
│   │   │   ├── narrative_unit_detection.py
│   │   │   └── energy_curve.py
│   │   ├── candidate_generation/    ← NEW V2 Stage 3
│   │   │   ├── __init__.py
│   │   │   ├── narrative_unit_strategy.py
│   │   │   ├── energy_peak_strategy.py
│   │   │   ├── qa_claim_strategy.py
│   │   │   └── visual_ocr_strategy.py
│   │   ├── boundary_refinement/     ← NEW V2 Stage 4 + B.5
│   │   │   ├── __init__.py
│   │   │   ├── snap_points.py
│   │   │   ├── boundary_optimizer.py
│   │   │   └── multi_hypothesis.py
│   │   ├── context_sufficiency/     ← NEW V2 Stage 5
│   │   │   ├── __init__.py
│   │   │   └── evaluator.py
│   │   ├── scoring/                 ← NEW V2 Stage 6 + B.4 + B.6 + B.7 + B.14
│   │   │   ├── __init__.py
│   │   │   ├── model_orchestrator.py    ← V2 §B.3
│   │   │   ├── tiered_cascade.py        ← V2 §B.3
│   │   │   ├── reasoning_trace.py       ← V2 §B.4
│   │   │   ├── signal_group.py          ← narrative, emotional, etc.
│   │   │   ├── platform_fit.py          ← V2 §B.14
│   │   │   ├── confidence.py            ← V2 §B.7
│   │   │   └── adversarial_critique.py  ← V2 §B.6
│   │   ├── deduplication/           ← NEW V2 Stage 7
│   │   │   ├── __init__.py
│   │   │   ├── story_fingerprint.py
│   │   │   └── clusterer.py
│   │   ├── curation/                ← NEW V2 Stage 8
│   │   │   ├── __init__.py
│   │   │   └── portfolio_selector.py
│   │   ├── memory/                  ← NEW V2 §B.10
│   │   │   ├── __init__.py
│   │   │   └── creator_profile.py
│   │   ├── human_review/            ← NEW V2 §B.8
│   │   │   ├── __init__.py
│   │   │   └── routing_queue.py
│   │   └── evaluation/              ← NEW V2 §B.9
│   │       ├── __init__.py
│   │       ├── golden_set.py
│   │       ├── shadow_mode.py
│   │       └── drift_monitor.py
│   └── video_rendering_engine/      ← REUSE
├── infrastructure/
│   └── database/
│       ├── models.py                ← EXTEND (new V2 tables)
│       └── repository.py            ← EXTEND (new CRUD for V2)
└── tests/                           ← NEW integration/evaluation tests
    ├── golden_set/
    └── integration/
```

---

## 7. Risks

### 7.1 High Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| **LLM cost explosion** | High | Critical | Tiered cascade (V2 §B.3) is mandatory, not optional. Start with cheapest viable model. Cache identical LLM calls. |
| **Vision/OCR latency** | High | High | Adaptive density sampling (denser near events, sparse for static). Independent parallel subtasks. GPU queue isolation. |
| **Quality regression vs V1** | Medium | Critical | Shadow mode evaluation (V2 §B.9) from day one. Golden dataset built before any V2 code is deployed. Feature flag for instant rollback. |
| **Content-type misclassification** | Medium | High | Fallback to "general" profile. Sample-based human review (V2 §B.8) catches systematic errors. |
| **Evaluation harness not built early** | Medium | Critical | This is the #1 risk to long-term iteration ability. Golden dataset and shadow mode MUST be Phase A, not deferred. |

### 7.2 Medium Risks

| Risk | Mitigation |
|------|-----------|
| **Database schema migration complexity** | Additive-only migrations for new V2 tables. Old `ClipCandidateRecord` deprecated but kept for V1 fallback. |
| **Celery task chaining complexity** | Pipeline orchestrator task pattern (a single orchestrator that calls each substage) rather than hard-linked task chains. Easier to test, debug, and re-run partially. |
| **Adversarial critique correlated blind spots** | Use different model providers for primary judgment vs. critique where budget allows. Document which models were used per pipeline_version. |
| **Cross-video memory cold start** | Memory is read-only passive in Phase 1; does not affect output quality until sufficient data accumulates. |
| **Rendering engine interface changes** | The V2 `ClipIntelligencePackage` contract is designed to be backward-compatible with `EditableClip`. No rendering changes needed. |

---

## 8. Technical Debt

### 8.1 Existing Debt (To Address During Migration)

| Item | Severity | Location | Resolution |
|------|----------|----------|------------|
| **Scattered configuration** | Medium | Multiple `config.py` files, `AcquisitionConfig`, `ClipDetectionConfig`, `InfrastructureConfig` | Consolidate into a single hierarchical config with database-backed tuning overrides. Address during Phase A. |
| **No test coverage for clip detection** | High | `services/clip_detection_engine/` has no tests for the actual scoring/ranking logic | Golden dataset + evaluation harness (V2 §B.9) will serve as the primary test mechanism. |
| **Hardcoded Docker paths** | Low | `/usr/bin` for ffmpeg path | Make configurable via env var. |
| **No migration scripts** | Low | Database models have no Alembic or migration history | Add Alembic or manual versioned migration scripts. |
| **`orchestration/queue/serializers.py`** | Low | Written for V1 - may not handle V2 complex types | Extend serializers for V2 data structures. |

### 8.2 Debt from Architecture Overlaps

| Item | Severity | Resolution |
|------|----------|------------|
| **Old `ClipCandidateRecord` vs new V2 models** | Medium | Keep old table for V1 fallback. New V2 tables supersede it. Migration script for V1→V2 data transfer when V1 is eventually deprecated. |
| **Dual code paths during migration** | Low | Feature flag isolates V1 and V2. Code is additive, not replace-until-validated. Old code is deleted in a later phase after V2 is stable. |

---

## 9. Recommended Implementation Order

### ✦ Phase A: Foundation (Weeks 1-6)

**Objective:** Build the architectural substrate without changing any behavior. Establish evaluation infrastructure.

**Milestone A1: Evaluation Harness** (Weeks 1-3)
- Build golden benchmark set: 20-30 videos across content types with human-labeled ideal clips
- Build shadow mode comparison framework
- Build drift/anomaly monitors
- Write prompt versioning infrastructure
- **No impact on V1 pipeline.** Runs independently.

**Milestone A2: Extended Database Schema** (Weeks 3-4)
- Add new models: `ContentTypeProfile`, `StructuralMapRecord`, `NarrativeUnitRecord`, `CandidateV2Record`, `PipelineEvalRun`, `CreatorMemory`, `HumanReviewDecision`
- Add `TuningParameter` config table
- Add `pipeline_version` field to `MediaJob`
- Extend `Repository` with CRUD for new models
- **Backward compatible.** Old models unchanged.

**Milestone A3: Feature Flag + Pipeline Orchestrator** (Weeks 5-6)
- Add `PIPELINE_VERSION=v1|v2` config
- Build `PipelineOrchestrator` task that routes to V1 or V2 based on flag
- Add V2 queue names to Celery config (queues exist but remain empty)
- **V1 behavior is identical.** V2 routes to a no-op "not implemented" path that falls back to V1.

**Files affected:**
- NEW: `services/clip_intelligence/evaluation/golden_set.py`
- NEW: `services/clip_intelligence/evaluation/shadow_mode.py`
- NEW: `services/clip_intelligence/evaluation/drift_monitor.py`
- NEW: `orchestration/pipeline_orchestrator.py`
- EXTEND: `infrastructure/database/models.py`
- EXTEND: `infrastructure/database/repository.py`
- EXTEND: `infrastructure/config.py`
- EXTEND: `orchestration/celery_app.py`
- EXTEND: `orchestration/tasks/clip_detection.py`

**Estimated effort:** 1 engineer × 6 weeks
**Risks:** Low — additive changes only. No behavior change until Phase B.

---

### ✦ Phase B: Core Intelligence (Weeks 7-18)

**Objective:** Build the core V2 clip intelligence pipeline (Stages 1-4). Replace the internal algorithm while keeping the external task interface intact.

**Milestone B1: Stage 2 — Structural Analysis** (Weeks 7-10)
- Build topic segmentation (embedding-based + LLM merge/pass)
- Build narrative unit detection (LLM pass over topic segments)
- Build energy curve (prosody + speaking rate + audio events)
- All outputs stored to `StructuralMapRecord`
- **V1 clip detection still runs. V2 structural analysis runs in parallel, outputs logged but not consumed.**

**Milestone B2: Stage 1 — Cheap Feature Extraction** (Weeks 10-12)
- Build prosody extraction (pitch, energy, speaking rate, pause detection)
- Build audio event detection (laughter, applause, music, silence)
- Build scene cut detection
- These are cheap enough to run on every video
- Output stored to `TimelineFeatureGraph`
- **Vision/OCR/emotion deferred to Phase D.**

**Milestone B3: Stage 3 — Candidate Generation** (Weeks 12-14)
- Build narrative-unit-based generator (primary, highest precision)
- Build energy-peak generator
- Build QA/claim generator
- Visual/OCR generator deferred to Phase D (no vision data yet)
- Candidates stored to `CandidateV2Record`

**Milestone B4: Stage 4 — Boundary Refinement** (Weeks 14-16)
- Build snap-point extraction (sentence boundaries, prosody pauses, speaker turns, scene cuts)
- Build boundary optimization (search over top-K combinations)
- Build multi-hypothesis generation (tight + full-context variants)
- Boundary metadata stored with each candidate

**Milestone B5: V2 Pipeline Integration** (Weeks 16-18)
- Wire Stages 2-4 into the pipeline orchestrator
- V2 outputs logged and stored alongside V1 outputs
- Shadow mode comparison begins (V1 vs V2 candidates)
- **Rendering and export still consume V1 clips.** V2 is evaluation-only.

**Files affected:**
- NEW: `services/clip_intelligence/feature_extraction/prosody.py`
- NEW: `services/clip_intelligence/feature_extraction/scene_detection.py`
- NEW: `services/clip_intelligence/feature_extraction/audio_events.py`
- NEW: `services/clip_intelligence/structural_analysis/topic_segmentation.py`
- NEW: `services/clip_intelligence/structural_analysis/narrative_unit_detection.py`
- NEW: `services/clip_intelligence/structural_analysis/energy_curve.py`
- NEW: `services/clip_intelligence/candidate_generation/*.py`
- NEW: `services/clip_intelligence/boundary_refinement/*.py`
- NEW: `services/clip_intelligence/contracts/timeline_graph.py`
- NEW: `services/clip_intelligence/contracts/structural_map.py`
- NEW: `services/clip_intelligence/contracts/candidate.py`
- EXTEND: `orchestration/tasks/pipeline_v2/structural_analysis.py`
- EXTEND: `orchestration/tasks/pipeline_v2/candidate_generation.py`
- EXTEND: `orchestration/tasks/pipeline_v2/boundary_refinement.py`

**Estimated effort:** 2 engineers × 12 weeks
**Risks:** Medium — LLM-based narrative unit detection may need prompt iteration. Golden dataset from Phase A provides quality benchmarks.

---

### ✦ Phase C: Scoring & Curation (Weeks 19-28)

**Objective:** Build V2 Stages 5-9. Replace the top-N cutoff with proper curation. V2 clips begin feeding into rendering.

**Milestone C1: Stage 6 — Scoring Engine** (Weeks 19-22)
- Build model orchestration layer (tiered cascade: cheap→mid→frontier)
- Build reasoning-before-scoring (structured editor cognition trace)
- Build signal groups: narrative, emotional, delivery, structural
- Build platform-fit signals
- Build composite scoring with weighted ensemble
- **Shadow mode: compare V2 scores to V1 engagement scores.**

**Milestone C2: Stage 5 — Context Sufficiency** (Weeks 22-23)
- Build context sufficiency evaluator (referential closure, premise dependency, standalone coherence)
- Implement expand-start/expand-end/reject actions
- **Runs on all V2 candidates. Logs rejection rates.**

**Milestone C3: Stage 7 — Semantic Deduplication** (Weeks 23-24)
- Build story fingerprint embedding (LLM-generated "what happens and what's the payoff" summary)
- Build cosine-similarity clustering with adjustable threshold
- Build alternate-angle detection for near-tied clusters
- **Shadow mode: compare dedup rates to V1's timestamp-only dedup.**

**Milestone C4: Stage 8 — Portfolio Curation** (Weeks 24-26)
- Build portfolio optimizer (quality floor, coverage, diminishing returns, runtime-aware scaling)
- Build confidence-aware selection
- Route borderline candidates to human review queue (even before UI exists, log routing decisions)
- **V2 selection starts feeding into rendering. Feature flag controls which pipeline's output renders.**

**Milestone C5: Stage 9 — Output Package + Adversarial Critique** (Weeks 26-28)
- Build output package assembler (selected + notable-rejected candidates)
- Build adversarial critique (Tier 3 only, on near-finalists)
- Build confidence estimation across all signals
- Wire into rendering task (convert `ClipIntelligencePackage` → `EditableClip`s for existing renderer)
- **V2 pipeline fully operational. Feature flag controls rollout.**

**Milestone C6: Confidence & Uncertainty** (Phase C, integrated)
- Multi-sample LLM judgment for confidence proxy
- Confidence propagation from feature extractors
- Confidence-aware curation

**Files affected:**
- NEW: `services/clip_intelligence/scoring/*.py` (8 files)
- NEW: `services/clip_intelligence/context_sufficiency/evaluator.py`
- NEW: `services/clip_intelligence/deduplication/*.py`
- NEW: `services/clip_intelligence/curation/portfolio_selector.py`
- NEW: `services/clip_intelligence/scoring/adversarial_critique.py`
- NEW: `services/clip_intelligence/scoring/confidence.py`
- NEW: `services/clip_intelligence/contracts/output_package.py`
- NEW: `orchestration/tasks/pipeline_v2/*.py` (remaining tasks)
- EXTEND: `orchestration/tasks/rendering.py` (accept V2 output package)
- EXTEND: `orchestration/pipeline_orchestrator.py`

**Estimated effort:** 2 engineers × 10 weeks
**Risks:** Medium-High — scoring calibration without real engagement data is heuristic by nature. Golden dataset quality determines success.

---

### ✦ Phase D: Multimodal Expansion (Weeks 29-34)

**Objective:** Add vision/OCR features to Stage 1. Enable visual-triggered candidate generation and vision-influenced scoring.

**Milestone D1: OCR + Visual Embeddings** (Weeks 29-31)
- Build OCR extraction (adaptive density, triggered by scene cuts and energy peaks)
- Build visual embedding sampling
- Integrate into TimelineFeatureGraph
- Add visual-triggered candidate generator

**Milestone D2: Emotion Estimation** (Weeks 31-32)
- Build facial emotion extraction (adaptive density)
- Integrate into scoring signals (emotional intensity)

**Milestone D3: Format Router Integration** (Weeks 32-34)
- Build content-type classifier
- Route expert rubrics based on content type
- Adaptive sampling density based on content type
- **This upgrades scoring precision for tutorials, stand-up, interviews, etc.**

**Files affected:**
- NEW: `services/clip_intelligence/feature_extraction/ocr.py`
- NEW: `services/clip_intelligence/feature_extraction/visual_embeddings.py`
- NEW: `services/clip_intelligence/feature_extraction/emotion.py`
- NEW: `services/clip_intelligence/candidate_generation/visual_ocr_strategy.py`
- NEW: `services/clip_intelligence/content_type_router/*.py`

**Estimated effort:** 1 ML engineer + 1 backend engineer × 6 weeks
**Risks:** High — vision extraction is expensive and may require GPU workers. OCR quality varies significantly across content types.

---

### ✦ Phase E: Advanced (Weeks 35-42)

**Objective:** Cross-video memory, human review, feedback loop. Make the system self-improving.

**Milestone E1: Cross-Video Memory** (Weeks 35-37)
- Build creator/channel profile store
- Build cross-video story fingerprint index (pgvector or FAISS)
- Integrate cross-video novelty signal into scoring
- **Cold-start: no effect until sufficient per-creator data exists.**

**Milestone E2: Human Review Queue** (Weeks 37-39)
- Build routing logic (low-confidence-high-score, low-confidence content type, adversarial disagreement, random sample)
- Build review data contract (even before UI exists, log to database)
- Log reviewer decisions as training data

**Milestone E3: Feedback Ingestion** (Weeks 39-40)
- Implement `clip_outcome_event` and `creator_action_event` schemas
- Build outcome join logic (clip_id + pipeline_version → signals)
- Build calibration tracking (predicted vs actual engagement)
- **Passive: events not flowing yet until publishing exists. Schema ready.**

**Milestone E4: V1 Deprecation** (Weeks 41-42)
- After V2 has been production-validated for 4+ weeks in shadow mode + real use:
  - Remove V1 fallback code path
  - Archive `services/clip_detection_engine/`
  - Update `ClipCandidateRecord` migration to V2 schema
  - Clean up feature flags
  - Document final architecture

**Files affected:**
- NEW: `services/clip_intelligence/memory/*.py`
- NEW: `services/clip_intelligence/human_review/*.py`
- NEW: `infrastructure/database/models.py` (new event tables)

**Estimated effort:** 1-2 engineers × 8 weeks
**Risks:** Low-Medium — most of this is data plumbing. The human review UI is explicitly out of scope for Phase 1.

---

## 10. Challenging the Architecture

While the V2 architecture is generally sound, several aspects warrant criticism and adjustment:

### 10.1 Over-Engineered Scoring for Phase 1

**Architecture claim:** 20+ signals across 5 groups, each individually computed, combined via weighted ensemble.

**Challenge:** This is excessive for a Phase 1 system with zero real engagement data. Building 20+ LLM-based signal scorers before knowing which signals matter will waste engineering time and compute. The marginal value of the 15th signal over the 5th is near zero without outcome data to validate which signals correlate with real engagement.

**Recommendation:** Start with **5-6 high-signal dimensions** that capture the most variance in clip quality:
1. Hook strength (first 3 seconds)
2. Payoff clarity (ending resolves the hook)
3. Narrative completeness (does it have a beginning, middle, end)
4. Information density (value per second)
5. Emotional intensity (from prosody + transcript)
6. Boundary quality (from Stage 4)

Add additional signals in Phase E once there's outcome data to justify their marginal value. This cuts LLM cost by ~60% in Phase C while preserving >90% of the precision gain over V1.

### 10.2 Adversarial Critique Needs a Different Model

**Architecture claim:** Adversarial critique pass (V2 §B.6) uses the same model family, with only prompt framing as the distinction.

**Challenge:** Correlated blind spots. If the primary judgment and critique are both from GPT-4o, the critique will miss the same categories of error that the primary judgment makes.

**Recommendation:** Budget permitting, use a **different model provider** for the critique pass (e.g., Claude for primary, Gemini for critique, or GPT for primary, Claude for critique). If budget is constrained, a smaller fine-tuned model (e.g., Llama 3 8B fine-tuned on "find what's wrong with this clip" data) may provide more independent signal at lower cost than a second frontier-model call.

### 10.3 Cross-Video Memory Is Premature

**Architecture claim:** Build a "Creator/Channel World Model" (V2 §B.10) in Phase 1.

**Challenge:** A creator profile is empty until the creator has processed multiple videos. For a Phase 1 system with early adopters, the cold-start period will last months. The complexity of building and maintaining this store is not justified by the zero-value it provides during that period.

**Recommendation:** Build the **persistence layer** (table + repository) and the **within-video dedup enhancement** (story fingerprint embeddings stored per-video). Defer the full cross-video memory + novelty signal until there are at least 100+ multi-video creators. The schema should be designed for this future, but the active code path should be a no-op until enough data accumulates.

### 10.4 Build Order Correction

**Architecture claim (V1 §B.7):**
1. TimelineFeatureGraph + Stage 1 extractors (prosody + scene-cuts + diarization first)
2. Stage 2 structural analysis
3. Stage 3 candidate generation
4. Stage 4 boundary refinement
5. Stage 6 scoring
6. Stage 5 context sufficiency
7. Remaining Stage 3 generators
8. Stage 7 deduplication
9. Stage 8 portfolio curation
10. Stage 9 output package + wiring

**Challenge:** This order defers the **evaluation harness** and **adversarial critique** to the end, when they should be early foundations. Without an evaluation harness, every scoring change is unfalsifiable. Without adversarial critique, the quality ceiling of the scoring system is lower.

**Recommended build order (corrected):**
1. **Evaluation harness + golden dataset** ← Phase A (before any V2 intelligence code)
2. Content-type + format router ← Phase A (cheap, enables expert routing from day one)
3. Structural analysis (Stage 2) ← Phase B (highest-leverage whole-video understanding)
4. Cheap features (prosody, scene cuts, audio events) ← Phase B
5. Candidate generation (Stage 3) + boundary refinement (Stage 4) ← Phase B
6. Scoring engine (Stage 6) + context sufficiency (Stage 5) ← Phase C
7. **Adversarial critique** (V2 §B.6) ← Phase C (integrated with scoring, not deferred)
8. Semantic dedup (Stage 7) + curation (Stage 8) ← Phase C
9. Output package (Stage 9) + rendering integration ← Phase C
10. Vision/OCR/emotion expansion ← Phase D
11. Cross-video memory + feedback loop ← Phase E

### 10.5 Embedding/Vector Strategy Is Under-Specified

**Architecture claim:** Embeddings are mentioned for story fingerprints, creator memory, and semantic deduplication, but no storage/query strategy is defined.

**Recommendation:** For Phase 1, use **pgvector** on the existing PostgreSQL database for all embedding storage and similarity search. This avoids introducing a new infrastructure dependency. The existing `InfrastructureConfig` already supports PostgreSQL. Schema:

```python
from pgvector.sqlalchemy import Vector

class StoryFingerprint(Base):
    __tablename__ = "story_fingerprints"
    candidate_id: str = Column(String(64), primary_key=True)
    video_id: str = Column(String(64), ForeignKey("media_jobs.video_id"))
    embedding: Vector = Column(Vector(384))  # all-MiniLM-L6-v2
    summary: str = Column(Text)
    pipeline_version: str = Column(String(16))
```

For within-video dedup, in-process cosine similarity over numpy arrays (loaded from pgvector) is sufficient. Cross-video dedup uses pgvector's IVFFlat index.

### 10.6 LLM Caching Is Missing

**Architecture claim:** No mention of caching LLM results for identical inputs.

**Recommendation:** Every LLM call should be cacheable by key `(video_id, prompt_version, input_hash)`. Given that the same video will be processed multiple times during development iterations, this saves significant cost. Implementation:

```python
class LLMCache(Base):
    __tablename__ = "llm_cache"
    cache_key: str = Column(String(64), primary_key=True)  # sha256(video_id + prompt_version + input_hash)
    prompt_version: str = Column(String(32))
    model: str = Column(String(32))
    input_hash: str = Column(String(64))
    output_json: str = Column(JSONB)
    created_at: datetime = Column(DateTime)
    access_count: int = Column(Integer, default=0)
```

This is especially important during Phase B prompt iteration, where the same video may be re-processed 10+ times.

---

## 11. Estimated Engineering Effort

| Phase | Duration | Engineers | Total Person-Weeks | Key Dependencies |
|-------|----------|-----------|-------------------|------------------|
| A: Foundation | 6 weeks | 1 | 6 | None |
| B: Core Intelligence | 12 weeks | 2 | 24 | Phase A |
| C: Scoring & Curation | 10 weeks | 2 | 20 | Phase B |
| D: Multimodal Expansion | 6 weeks | 2 | 12 | Phase B |
| E: Advanced | 8 weeks | 1-2 | 12 | Phase C |
| **Total** | **42 weeks** | **1-2** | **74** | |

**Optimistic scenario** (golden dataset easy to build, LLM prompts converge quickly, V1 quality already decent): 28-32 weeks
**Conservative scenario** (multiple prompt iterations needed, vision extraction challenging, content-type diversity creates edge cases): 42-52 weeks

### Staffing Recommendations

| Role | Phases | FTE | Notes |
|------|--------|-----|-------|
| Senior backend engineer | A-E | 1 | Infrastructure, orchestration, API |
| ML/AI engineer | B-E | 1 | LLM prompting, scoring, evaluation |
| Additional backend engineer | C | 0.5 | Rendering integration, API extension |

Vision/OCR work in Phase D benefits from a dedicated ML engineer if available, but the adaptive-density approach keeps the compute manageable for a generalist.

---

## 12. Final Recommendation

**Proceed with Phased Migration, starting with Phase A.**

The current V1 codebase is well-architected and the migration plan is low-risk because:

1. **Phase A produces immediate value**: the golden dataset and evaluation harness create measurable quality baselines that benefit both V1 improvements and V2 development.
2. **V1 stays untouched** until Phase C (when V2 clips begin feeding into rendering). Even then, a feature flag provides instant rollback.
3. **The architecture is additive**: new code is written in new packages (`services/clip_intelligence/`), old code is deprecated but kept until validated.
4. **No infrastructure changes needed**: existing Celery, Redis, PostgreSQL, and storage all handle V2 with minor extensions.
5. **Incremental deployment**: each phase can be merged and deployed independently, reducing coordination overhead.

**Do NOT:**

- Rewrite the existing clip detection engine in place. Write `services/clip_intelligence/` as a new package alongside it.
- Build all 20+ scoring signals before validating which ones matter. Start with 5-6, add iteratively.
- Defer the evaluation harness. It is the single most important component for long-term quality iteration.
- Attempt to build cross-video memory before there's enough data to populate it. Design the schema, build the persistence, but make the active code path a no-op.
- Use the same model for primary judgment and adversarial critique. Spend the marginal cost on model diversity, not prompt diversity alone.

**Start with:** Build the golden dataset, evaluation harness, and extended database schema (Phase A). These require no changes to the running pipeline and establish the measurement infrastructure that every subsequent phase depends on.
