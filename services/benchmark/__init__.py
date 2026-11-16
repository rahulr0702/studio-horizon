"""
services/benchmark — Studio Horizon Benchmark Harness.

INTERNAL ENGINEERING PLATFORM — not a user-facing feature.

Used to continuously measure and improve the intelligence pipeline.
Every future Sprint, ML upgrade, architecture change, and optimization
must pass through this benchmark framework.

Version 1: Sequential execution with per-stage timing, memory tracking,
artifact persistence, and structured reporting (JSON + Markdown).
"""

from __future__ import annotations

from .models import (
    BenchmarkArtifact,
    BenchmarkConfig,
    BenchmarkDataset,
    BenchmarkMetric,
    BenchmarkReport,
    BenchmarkRun,
    BenchmarkSuiteConfig,
    DatasetSourceType,
    StageResult,
)
from .pipeline import BenchmarkPipelineExecutor
from .reporting import (
    generate_json_report,
    generate_markdown_report,
    generate_report,
)

__all__ = [
    "BenchmarkArtifact",
    "BenchmarkConfig",
    "BenchmarkDataset",
    "BenchmarkMetric",
    "BenchmarkPipelineExecutor",
    "BenchmarkReport",
    "BenchmarkRun",
    "BenchmarkSuiteConfig",
    "DatasetSourceType",
    "StageResult",
    "generate_json_report",
    "generate_markdown_report",
    "generate_report",
]
