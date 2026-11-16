"""
services/candidate_ranking/__init__.py

Candidate Ranking — Studio Horizon's third decision-making module.

Exposes the public API for ranking candidate clips using
content-type-aware policies and evaluation evidence.
"""

from .engine import CandidateRankingEngine
from .models import (
    CandidateRankingLayer,
    CandidateRankingProfile,
    DimensionWeight,
    RankedCandidate,
    RankingConfig,
    RankingPolicy,
)
from .policies import (
    POLICY_REGISTRY,
    list_available_policies,
    select_policy,
)

__all__ = [
    "CandidateRankingEngine",
    "CandidateRankingLayer",
    "CandidateRankingProfile",
    "DimensionWeight",
    "RankedCandidate",
    "RankingConfig",
    "RankingPolicy",
    "POLICY_REGISTRY",
    "list_available_policies",
    "select_policy",
]
