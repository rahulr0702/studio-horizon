from __future__ import annotations

from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from ..storage.path_resolver import PathResolver, default_resolver
from .asset_registry import AssetRegistry, default_asset_registry
from .models import (
    ALL_ASSET_RELATIONSHIPS,
    AssetDescriptor,
    AssetRelationship,
    AssetType,
    DependencyValidationResult,
)


class DependencyValidator:
    def __init__(
        self,
        registry: AssetRegistry = default_asset_registry,
        resolver: PathResolver = default_resolver,
        logger: StorageLogger = default_storage_logger,
        relationships: Optional[list[AssetRelationship]] = None,
    ) -> None:
        self._registry = registry
        self._resolver = resolver
        self._logger = logger
        self._relationships = relationships or ALL_ASSET_RELATIONSHIPS

    def get_dependents(self, artifact_type: AssetType) -> list[AssetType]:
        return [
            rel.dependent
            for rel in self._relationships
            if rel.dependency == artifact_type
        ]

    def get_dependencies(self, artifact_type: AssetType) -> list[AssetType]:
        return [
            rel.dependency
            for rel in self._relationships
            if rel.dependent == artifact_type
        ]

    def validate_deletion(
        self,
        artifact_type: AssetType,
        video_id: str,
    ) -> DependencyValidationResult:
        dependents = self.get_dependents(artifact_type)
        dependent_assets: list[AssetDescriptor] = []

        for dep_type in dependents:
            assets = self._registry.scan_video(video_id, artifact_types=[dep_type])
            dependent_assets.extend(assets)

        has_dependents = len(dependent_assets) > 0
        dependent_types = list({a.artifact_type for a in dependent_assets})

        if has_dependents:
            names = ", ".join(sorted(t.value for t in dependent_types))
            message = (
                f"Cannot delete {artifact_type.value} for {video_id}: "
                f"found dependents ({names})"
            )
        else:
            message = f"Safe to delete {artifact_type.value} for {video_id}"

        return DependencyValidationResult(
            asset_type=artifact_type,
            video_id=video_id,
            has_dependents=has_dependents,
            dependent_types=dependent_types,
            dependent_assets=dependent_assets,
            is_valid=not has_dependents,
            message=message,
        )

    def validate_chain(
        self,
        video_id: str,
    ) -> list[DependencyValidationResult]:
        results: list[DependencyValidationResult] = []
        for at in AssetType:
            result = self.validate_deletion(at, video_id)
            results.append(result)
        return results

    def find_missing_dependencies(
        self,
        video_id: str,
    ) -> list[str]:
        missing: list[str] = []

        for rel in self._relationships:
            dep = rel.dependency
            dependent = rel.dependent

            dep_assets = self._registry.scan_video(video_id, artifact_types=[dep])
            depd_assets = self._registry.scan_video(video_id, artifact_types=[dependent])

            if depd_assets and not dep_assets:
                missing.append(
                    f"{dependent.value} requires {dep.value} but {dep.value} is missing"
                )

        return missing


# Module-level default
default_dependency_validator = DependencyValidator()
