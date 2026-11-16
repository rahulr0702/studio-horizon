"""
services/portfolio_selection/__init__.py

Portfolio Selection — Studio Horizon's fourth decision-making module.

Exposes the public API for selecting the optimal collection of clips
from a ranked candidate list using constrained optimization.
"""

from .constraints import (
    CONSTRAINT_REGISTRY,
    check_all_constraints,
    get_violations,
)
from .engine import PortfolioSelectionEngine
from .models import (
    PortfolioConfig,
    PortfolioProfile,
    PortfolioSelectionLayer,
    RejectedCandidate,
    SelectedCandidate,
    SelectionConstraint,
    SelectionEvidence,
    SelectionObjective,
)
from .objectives import (
    OBJECTIVE_REGISTRY,
    compute_all_objectives,
    compute_weighted_score,
)

__all__ = [
    "CONSTRAINT_REGISTRY",
    "OBJECTIVE_REGISTRY",
    "PortfolioConfig",
    "PortfolioProfile",
    "PortfolioSelectionEngine",
    "PortfolioSelectionLayer",
    "RejectedCandidate",
    "SelectedCandidate",
    "SelectionConstraint",
    "SelectionEvidence",
    "SelectionObjective",
    "check_all_constraints",
    "compute_all_objectives",
    "compute_weighted_score",
    "get_violations",
]
