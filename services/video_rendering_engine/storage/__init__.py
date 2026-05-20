"""
Storage integration — persistent render artifact management.
"""

from services.video_rendering_engine.storage.integration import (
    RenderStorage,
    default_render_storage,
)

__all__ = [
    "RenderStorage",
    "default_render_storage",
]
