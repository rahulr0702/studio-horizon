"""
services/scene_intelligence — Scene Intelligence Engine.

Answers the question "what visual environment exists during each
semantic segment?" by classifying scene types using content profile
heuristics and existing scene cut metadata.

V1 is purely heuristic — no computer vision models required. Designed
for future ML replacement (frame-level CV models, multimodal
transformers) via the same SceneLayer output contract.

Consumers: rendering engine (scene-aware cropping), candidate generation
(scene-diverse clip selection), thumbnail selection, analytics.
"""

from __future__ import annotations

from .models import (
    SceneConfig,
    SceneLayer,
    SceneProfile,
    SceneSegment,
    SceneTransition,
    SceneType,
)

__all__ = [
    "SceneConfig",
    "SceneLayer",
    "SceneProfile",
    "SceneSegment",
    "SceneTransition",
    "SceneType",
]
