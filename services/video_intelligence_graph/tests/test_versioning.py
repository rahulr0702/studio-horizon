"""
tests/test_versioning.py

Unit tests for the SchemaRegistry.
"""

from __future__ import annotations

import pytest

from services.video_intelligence_graph.versioning import (
    GraphLayerType,
    SchemaRegistry,
    LATEST_SCHEMA_VERSIONS,
)


class TestGraphLayerType:

    def test_all_layers_have_latest_version(self):
        for lt in GraphLayerType:
            assert lt.value in [e.value for e in GraphLayerType]
            assert lt in LATEST_SCHEMA_VERSIONS

    def test_sixteen_layers(self):
        assert len(GraphLayerType) >= 16  # Growing set of layer types


class TestSchemaRegistry:

    def test_register_and_deserialize(self):
        registry = SchemaRegistry()
        registry.register_deserializer(
            GraphLayerType.METADATA, 1, lambda raw: raw,
        )
        assert registry.supports(GraphLayerType.METADATA, 1)
        result = registry.deserialize(GraphLayerType.METADATA, 1, {"key": "val"})
        assert result == {"key": "val"}

    def test_deserialize_unknown_raises(self):
        registry = SchemaRegistry()
        with pytest.raises(ValueError, match="No deserializer registered"):
            registry.deserialize(GraphLayerType.TRANSCRIPT, 99, {})

    def test_validate_without_validator(self):
        registry = SchemaRegistry()
        registry.register_deserializer(
            GraphLayerType.STRUCTURE, 1, lambda raw: raw,
        )
        assert registry.validate(GraphLayerType.STRUCTURE, 1, {}) is True

    def test_validate_with_validator(self):
        registry = SchemaRegistry()
        registry.register_deserializer(
            GraphLayerType.CANDIDATES, 1, lambda raw: raw,
            validator=lambda instance: isinstance(instance, dict),
        )
        assert registry.validate(GraphLayerType.CANDIDATES, 1, {}) is True
        assert registry.validate(GraphLayerType.CANDIDATES, 1, []) is False

    def test_latest_version(self):
        registry = SchemaRegistry()
        for lt in GraphLayerType:
            assert registry.latest_version(lt) == LATEST_SCHEMA_VERSIONS[lt]
