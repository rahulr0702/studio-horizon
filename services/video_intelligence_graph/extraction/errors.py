"""Explicit failure types for media signal extraction.

These exceptions let the orchestrator distinguish a missing optional
capability from a real analysis failure without silently substituting
synthetic data.
"""

from __future__ import annotations


class AnalysisError(RuntimeError):
    """Base class for media analysis failures."""


class AnalysisUnavailable(AnalysisError):
    """The media or a required capability is not available."""


class AnalysisFailed(AnalysisError):
    """Analysis was attempted but could not produce valid measurements."""
