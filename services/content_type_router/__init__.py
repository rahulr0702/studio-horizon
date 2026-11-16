"""
services/content_type_router — Content Type Router.

Determines the optimal processing strategy for a video by inspecting all
available signals in the Video Brain. Produces a ContentProcessingProfile
that guides every downstream intelligence module.

This is the first intelligent decision-maker in the Studio Horizon pipeline.
It answers "HOW should we understand this video?" not "WHAT label should
we assign?"
"""

from __future__ import annotations

from .models import (
    ContentClassification,
    ContentProcessingProfile,
    ContentRoutingResult,
    ContentType,
    RouterConfig,
    SignalContribution,
    SignalType,
)
from .router import ContentTypeRouter

__all__ = [
    "ContentClassification",
    "ContentProcessingProfile",
    "ContentRoutingResult",
    "ContentType",
    "ContentTypeRouter",
    "RouterConfig",
    "SignalContribution",
    "SignalType",
]
