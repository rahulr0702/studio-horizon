"""
services/video_intelligence_graph/versioning.py

Central schema version registry for the Video Intelligence Graph.

Every graph layer carries a schema_version. When reading a layer record,
the caller checks the SchemaRegistry to find the correct deserializer.
This enables safe schema evolution: old records remain readable after
new fields are added in later schema versions.

Usage:
    registry = SchemaRegistry()
    data = registry.deserialize(layer_type, version, raw_json)
    validated = registry.validate(layer_type, version, data)
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Callable


class GraphLayerType(str, Enum):
    """Logical layers and intelligence modules of the Video Intelligence Graph."""

    METADATA = "metadata"
    TRANSCRIPT = "transcript"
    FEATURES = "features"
    STRUCTURE = "structure"
    CANDIDATES = "candidates"
    OUTPUT = "output"
    CONTENT_ROUTING = "content_routing"
    SEGMENT = "segment"
    TOPIC = "topic"
    SPEAKER = "speaker"
    SCENE = "scene"
    EMOTION = "emotion"
    STORY = "story"
    CANDIDATE_GENERATION = "candidate_generation"
    CANDIDATE_EVALUATION = "candidate_evaluation"
    CANDIDATE_RANKING = "candidate_ranking"
    PORTFOLIO_SELECTION = "portfolio_selection"
    BOUNDARY_REFINEMENT = "boundary_refinement"
    RENDERING = "rendering"
    DECISION_TRACE = "decision_trace"


# Current schema version for each layer type
LATEST_SCHEMA_VERSIONS: dict[GraphLayerType, int] = {
    GraphLayerType.METADATA: 1,
    GraphLayerType.TRANSCRIPT: 1,
    # v2 adds explicit analysis metadata, speech intervals, and frame
    # observations. Older v1 records remain readable because every new field
    # has a safe default.
    GraphLayerType.FEATURES: 2,
    GraphLayerType.STRUCTURE: 2,
    GraphLayerType.CANDIDATES: 1,
    GraphLayerType.OUTPUT: 1,
    GraphLayerType.CONTENT_ROUTING: 1,
    GraphLayerType.SEGMENT: 1,
    GraphLayerType.TOPIC: 1,
    GraphLayerType.SPEAKER: 1,
    GraphLayerType.SCENE: 1,
    GraphLayerType.EMOTION: 1,
    GraphLayerType.STORY: 1,
    GraphLayerType.CANDIDATE_GENERATION: 1,
    GraphLayerType.CANDIDATE_EVALUATION: 1,
    GraphLayerType.CANDIDATE_RANKING: 1,
    GraphLayerType.PORTFOLIO_SELECTION: 1,
    GraphLayerType.BOUNDARY_REFINEMENT: 1,
    GraphLayerType.RENDERING: 1,
    GraphLayerType.DECISION_TRACE: 1,
}


class SchemaRegistry:
    """
    Tracks known schema versions per graph layer and provides
    deserialization dispatch.

    Producers call ``register_version`` to announce support for a new
    schema version. Consumers call ``deserialize`` which picks the right
    handler or raises if the version is unknown.

    Thread-safe: read-only after registration.
    """

    def __init__(self) -> None:
        self._deserializers: dict[tuple[GraphLayerType, int], Callable[[dict[str, Any]], Any]] = {}
        self._validators: dict[tuple[GraphLayerType, int], Callable[[Any], bool]] = {}

    def register_deserializer(
        self,
        layer_type: GraphLayerType,
        version: int,
        deserializer: Callable[[dict[str, Any]], Any],
        validator: Callable[[Any], bool] | None = None,
    ) -> None:
        key = (layer_type, version)
        self._deserializers[key] = deserializer
        if validator is not None:
            self._validators[key] = validator

    def deserialize(
        self,
        layer_type: GraphLayerType,
        version: int,
        raw: dict[str, Any],
    ) -> Any:
        key = (layer_type, version)
        handler = self._deserializers.get(key)
        if handler is None:
            raise ValueError(
                f"No deserializer registered for {layer_type.value} v{version}"
            )
        return handler(raw)

    def validate(self, layer_type: GraphLayerType, version: int, instance: Any) -> bool:
        key = (layer_type, version)
        validator = self._validators.get(key)
        if validator is None:
            return True
        return validator(instance)

    def supports(self, layer_type: GraphLayerType, version: int) -> bool:
        return (layer_type, version) in self._deserializers

    def latest_version(self, layer_type: GraphLayerType) -> int:
        return LATEST_SCHEMA_VERSIONS.get(layer_type, 1)


default_schema_registry = SchemaRegistry()
