"""
services/benchmark/reporting.py

Benchmark report generation for Studio Horizon.

Produces structured reports from BenchmarkRun objects. Supports
machine-readable (JSON) and human-readable (Markdown) output formats.
Reports are designed for comparison across runs and trend analysis.

Design:
  - JSON report: complete machine-readable dump. Consumed by dashboards,
    CI systems, and comparison scripts.
  - Markdown report: human-readable summary with tables and highlights.
    Designed for PR comments, email summaries, and quick reviews.
  - Trend keys: a flat dict of key metrics for cross-run comparison.
  - Extensible: new metric types produce new report sections without
    changing the report schema.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from .models import (
    BenchmarkMetric,
    BenchmarkReport,
    BenchmarkRun,
)

logger = logging.getLogger(__name__)


def generate_report(run: BenchmarkRun) -> BenchmarkReport:
    """Generate a complete benchmark report from a run.

    Produces both JSON and Markdown representations, plus a summary
    string and trend keys for cross-run comparison.

    Args:
        run: The completed benchmark run.

    Returns:
        A BenchmarkReport with json_report, markdown_report, summary, and trend_keys.
    """
    json_report = _build_json_report(run)
    markdown_report = _build_markdown_report(run)
    summary = _build_summary(run)
    trend_keys = _build_trend_keys(run)

    return BenchmarkReport(
        run_id=run.run_id,
        benchmark_version=run.benchmark_version,
        summary=summary,
        json_report=json_report,
        markdown_report=markdown_report,
        trend_keys=trend_keys,
    )


def generate_json_report(run: BenchmarkRun) -> str:
    """Generate a JSON-formatted report string."""
    return _build_json_report(run)


def generate_markdown_report(run: BenchmarkRun) -> str:
    """Generate a Markdown-formatted report string."""
    return _build_markdown_report(run)


# ── JSON Report ───────────────────────────────────────────────────────────

def _build_json_report(run: BenchmarkRun) -> str:
    """Build a complete machine-readable JSON report."""
    report: dict[str, Any] = {
        "meta": {
            "report_type": "studio_horizon_benchmark",
            "benchmark_version": run.benchmark_version,
            "run_id": run.run_id,
            "generated_at": run.generated_at.isoformat(),
            "git_commit": run.git_commit,
            "platform_info": run.platform_info,
        },
        "config": run.config.model_dump(mode="json"),
        "dataset": run.dataset_entry.model_dump(mode="json"),
        "summary": {
            "total_elapsed_seconds": run.total_elapsed_seconds,
            "total_stages_run": run.total_stages_run,
            "stages_succeeded": run.total_stages_succeeded,
            "stages_failed": run.total_stages_failed,
            "stages_skipped": run.total_stages_skipped,
            "all_succeeded": run.all_succeeded,
            "error_summary": run.error_summary,
        },
        "engine_versions": run.engine_versions,
        "schema_versions": run.schema_versions,
        "stages": {},
        "metrics": [m.model_dump(mode="json") for m in run.metrics],
        "artifacts": [a.model_dump(mode="json") for a in run.artifacts],
    }

    for stage_name, result in run.stages.items():
        stage_dict = result.model_dump(mode="json")
        # Convert datetime to string for JSON
        if stage_dict.get("started_at"):
            stage_dict["started_at"] = stage_dict["started_at"]
        if stage_dict.get("completed_at"):
            stage_dict["completed_at"] = stage_dict["completed_at"]
        report["stages"][stage_name] = stage_dict

    return json.dumps(report, indent=2, default=str)


# ── Markdown Report ───────────────────────────────────────────────────────

def _build_markdown_report(run: BenchmarkRun) -> str:
    """Build a human-readable Markdown report."""
    lines: list[str] = []
    lines.append(f"# Studio Horizon Benchmark Report")
    lines.append(f"")
    lines.append(f"**Run ID:** {run.run_id}")
    lines.append(f"**Video:** {run.dataset_entry.video_id}")
    lines.append(f"**Label:** {run.dataset_entry.label or '(none)'}")
    lines.append(f"**Generated:** {run.generated_at.strftime('%Y-%m-%d %H:%M:%S UTC')}")
    if run.git_commit:
        lines.append(f"**Git Commit:** `{run.git_commit}`")
    lines.append(f"")
    lines.append(f"## Summary")
    lines.append(f"")
    lines.append(f"| Metric | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| Total elapsed | {run.total_elapsed_seconds:.3f}s |")
    lines.append(f"| Stages run | {run.total_stages_run} |")
    lines.append(f"| Succeeded | {run.total_stages_succeeded} |")
    lines.append(f"| Failed | {run.total_stages_failed} |")
    lines.append(f"| Skipped | {run.total_stages_skipped} |")
    lines.append(f"| All succeeded | {'✅' if run.all_succeeded else '❌'} |")
    if run.error_summary:
        lines.append(f"| Errors | {run.error_summary} |")
    lines.append(f"")

    # Stage results table
    lines.append(f"## Stage Results")
    lines.append(f"")
    lines.append(f"| Stage | Status | Time (s) | Memory (MB) | Layer Size |")
    lines.append(f"|---|---|---|---|---|")
    for stage_name in run.stage_order:
        result = run.stages[stage_name]
        if result.skipped:
            status = "⏭️ Skipped"
            time_str = "—"
            mem_str = "—"
            size_str = "—"
        elif result.success:
            status = "✅ Pass"
            time_str = f"{result.elapsed_seconds:.4f}"
            mem_str = f"{result.memory_mb:.1f}" if result.memory_mb is not None else "—"
            size_str = str(result.layer_size) if result.layer_size is not None else "—"
        else:
            status = f"❌ Fail"
            time_str = f"{result.elapsed_seconds:.4f}"
            mem_str = f"{result.memory_mb:.1f}" if result.memory_mb is not None else "—"
            size_str = "—"
        lines.append(f"| {stage_name} | {status} | {time_str} | {mem_str} | {size_str} |")
    lines.append(f"")

    # Engine versions
    if run.engine_versions:
        lines.append(f"## Engine Versions")
        lines.append(f"")
        lines.append(f"| Stage | Version |")
        lines.append(f"|---|---|")
        for stage_name, version in sorted(run.engine_versions.items()):
            lines.append(f"| {stage_name} | {version} |")
        lines.append(f"")

    # Schema versions
    if run.schema_versions:
        lines.append(f"## Schema Versions")
        lines.append(f"")
        lines.append(f"| Component | Version |")
        lines.append(f"|---|---|")
        for component, version in sorted(run.schema_versions.items()):
            lines.append(f"| {component} | v{version} |")
        lines.append(f"")

    # Latency breakdown
    latency_metrics = [m for m in run.metrics if "latency" in m.tags and m.stage != "pipeline"]
    if latency_metrics:
        lines.append(f"## Stage Latency Breakdown")
        lines.append(f"")
        lines.append(f"| Stage | Latency (s) | % of Total |")
        lines.append(f"|---|---|---|")
        total_time = run.total_elapsed_seconds
        for lm in sorted(latency_metrics, key=lambda x: x.value, reverse=True):
            pct = (lm.value / max(total_time, 0.001)) * 100
            lines.append(f"| {lm.stage} | {lm.value:.4f} | {pct:.1f}% |")
        lines.append(f"")

    # Artifacts
    if run.artifacts:
        lines.append(f"## Artifacts Produced")
        lines.append(f"")
        lines.append(f"| Stage | Type | File | Size |")
        lines.append(f"|---|---|---|---|")
        for art in run.artifacts:
            size_str = f"{art.file_size_bytes / 1024:.1f} KB" if art.file_size_bytes else "—"
            lines.append(f"| {art.stage} | {art.artifact_type} | `{art.file_path}` | {size_str} |")
        lines.append(f"")

    # Error details
    failed_stages = [s for s in run.stages.values() if not s.success and not s.skipped]
    if failed_stages:
        lines.append(f"## Failure Details")
        lines.append(f"")
        for fs in failed_stages:
            lines.append(f"### {fs.stage_name}")
            lines.append(f"")
            lines.append(f"**Error:** {fs.error_message}")
            lines.append(f"")
            if fs.error_traceback:
                lines.append(f"```")
                lines.append(fs.error_traceback)
                lines.append(f"```")
                lines.append(f"")

    return "\n".join(lines)


# ── Summary string ────────────────────────────────────────────────────────

def _build_summary(run: BenchmarkRun) -> str:
    """Build a one-line summary of the benchmark run."""
    status = "ALL PASSED" if run.all_succeeded else f"{run.total_stages_failed} FAILED"
    return (
        f"Benchmark {run.run_id}: {run.total_stages_run} stages, "
        f"{run.total_elapsed_seconds:.2f}s total, "
        f"{status}"
    )


# ── Trend keys ────────────────────────────────────────────────────────────

def _build_trend_keys(run: BenchmarkRun) -> dict[str, float]:
    """Build a flat dict of key metrics for cross-run comparison.

    Trend keys are designed to be stored in a time-series database
    or compared across benchmark versions.
    """
    keys: dict[str, float] = {}

    keys["total_elapsed_seconds"] = run.total_elapsed_seconds
    keys["total_stages_run"] = float(run.total_stages_run)
    keys["stages_succeeded"] = float(run.total_stages_succeeded)
    keys["stages_failed"] = float(run.total_stages_failed)

    # Per-stage latency
    for stage_name, result in run.stages.items():
        if result.success and not result.skipped:
            keys[f"latency.{stage_name}"] = result.elapsed_seconds
        if result.layer_size is not None:
            keys[f"layer_size.{stage_name}"] = float(result.layer_size)
        if result.memory_mb is not None:
            keys[f"memory.{stage_name}"] = result.memory_mb

    # Schema versions as floats
    for component, version in run.schema_versions.items():
        keys[f"schema.{component}"] = float(version)

    return keys
