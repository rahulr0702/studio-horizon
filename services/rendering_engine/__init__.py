"""services/rendering_engine/ — V2 Rendering Engine.

Studio Horizon's FIRST production execution module.

Rendering answers ONE question only:
"How do we transform refined clip boundaries into finished video clips?"

Rendering does NOT:
  - generate candidates
  - evaluate clips
  - rank clips
  - select portfolios
  - adjust clip boundaries
  - generate captions
  - perform smart crop
  - apply transitions
  - publish videos
  - predict quality

It ONLY executes the rendering plan.
"""

from services.rendering_engine.models import (
    RenderedClip,
    RenderingLayer,
    RenderJobState,
    RenderProfile,
    RenderStatistics,
    RenderResult,
    RenderMetadata,
    RenderArtifacts,
)
from services.rendering_engine.engine import (
    RenderingEngine,
    default_rendering_engine,
)

__all__ = [
    "RenderedClip",
    "RenderingEngine",
    "RenderingLayer",
    "RenderJobState",
    "RenderProfile",
    "RenderStatistics",
    "RenderResult",
    "RenderMetadata",
    "RenderArtifacts",
    "default_rendering_engine",
]
