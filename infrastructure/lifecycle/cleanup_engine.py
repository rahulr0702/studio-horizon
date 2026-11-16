from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from ..storage.path_resolver import PathResolver, default_resolver
from .asset_registry import AssetRegistry, default_asset_registry
from .dependency_validator import DependencyValidator, default_dependency_validator
from .models import (
    AssetDescriptor,
    AssetType,
    CleanupAction,
    CleanupResult,
    DependencyValidationResult,
)
from .retention import RetentionManager, default_retention_manager


class CleanupEngine:
    def __init__(
        self,
        registry: AssetRegistry = default_asset_registry,
        validator: DependencyValidator = default_dependency_validator,
        retention: RetentionManager = default_retention_manager,
        resolver: PathResolver = default_resolver,
        logger: StorageLogger = default_storage_logger,
        config: InfrastructureConfig = default_infra_config,
    ) -> None:
        self._registry = registry
        self._validator = validator
        self._retention = retention
        self._resolver = resolver
        self._logger = logger
        self._config = config

    def delete_asset(
        self,
        asset: AssetDescriptor,
        dry_run: bool = True,
        force: bool = False,
    ) -> CleanupAction:
        if not force:
            validation = self._validator.validate_deletion(
                asset.artifact_type, asset.video_id
            )
            if not validation.is_valid:
                return CleanupAction(
                    asset=asset,
                    reason=validation.message,
                    dry_run=dry_run,
                )

        if dry_run:
            self._logger.info(
                f"[DRY-RUN] Would delete {asset.path} "
                f"({asset.size_bytes} bytes, type={asset.artifact_type.value})"
            )
            return CleanupAction(
                asset=asset,
                reason="dry-run",
                dry_run=True,
            )

        try:
            path = asset.path
            if path.exists():
                size = path.stat().st_size
                path.unlink()
                self._logger.artifact_deleted(path=path, size_bytes=size)
                return CleanupAction(
                    asset=asset,
                    reason="deleted",
                    dry_run=False,
                )
            else:
                return CleanupAction(
                    asset=asset,
                    reason="not_found",
                    dry_run=False,
                )
        except Exception as e:
            self._logger.error(f"Failed to delete {asset.path}: {e}")
            return CleanupAction(
                asset=asset,
                reason=f"error: {e}",
                dry_run=False,
            )

    def delete_video_assets(
        self,
        video_id: str,
        artifact_types: Optional[list[AssetType]] = None,
        dry_run: bool = True,
        force: bool = False,
    ) -> CleanupResult:
        types = artifact_types or list(AssetType)
        assets = self._registry.scan_video(video_id, artifact_types=types)
        result = CleanupResult(total_found=len(assets), dry_run=dry_run)

        for asset in assets:
            action = self.delete_asset(asset, dry_run=dry_run, force=force)
            result.actions.append(action)

            if "error" in action.reason:
                result.total_errors += 1
            elif action.reason == "deleted":
                result.total_removed += 1

        return result

    def delete_video_directory(
        self,
        video_id: str,
        artifact_type: AssetType,
        dry_run: bool = True,
        force: bool = False,
    ) -> CleanupResult:
        if not force:
            validation = self._validator.validate_deletion(artifact_type, video_id)
            if not validation.is_valid:
                return CleanupResult(
                    total_found=0,
                    total_removed=0,
                    total_errors=1,
                    actions=[
                        CleanupAction(
                            asset=AssetDescriptor(
                                artifact_type=artifact_type,
                                video_id=video_id,
                                filename="",
                                path=Path(""),
                            ),
                            reason=validation.message,
                            dry_run=dry_run,
                        )
                    ],
                    dry_run=dry_run,
                )

        try:
            dir_path = self._resolver.resolve_dir(artifact_type.value, video_id)
        except ValueError:
            return CleanupResult(dry_run=dry_run)

        if not dir_path.exists():
            return CleanupResult(dry_run=dry_run)

        if dry_run:
            self._logger.info(
                f"[DRY-RUN] Would remove directory {dir_path}"
            )
            return CleanupResult(
                total_found=1,
                dry_run=True,
                actions=[
                    CleanupAction(
                        asset=AssetDescriptor(
                            artifact_type=artifact_type,
                            video_id=video_id,
                            filename="",
                            path=dir_path,
                        ),
                        reason="dry-run",
                        dry_run=True,
                    )
                ],
            )

        try:
            shutil.rmtree(dir_path, ignore_errors=True)
            self._logger.artifact_deleted(path=dir_path, size_bytes=0)
            return CleanupResult(
                total_found=1,
                total_removed=1,
                dry_run=False,
                actions=[
                    CleanupAction(
                        asset=AssetDescriptor(
                            artifact_type=artifact_type,
                            video_id=video_id,
                            filename="",
                            path=dir_path,
                        ),
                        reason="deleted",
                        dry_run=False,
                    )
                ],
            )
        except Exception as e:
            self._logger.error(f"Failed to delete directory {dir_path}: {e}")
            return CleanupResult(
                total_found=1,
                total_removed=0,
                total_errors=1,
                dry_run=False,
                actions=[
                    CleanupAction(
                        asset=AssetDescriptor(
                            artifact_type=artifact_type,
                            video_id=video_id,
                            filename="",
                            path=dir_path,
                        ),
                        reason=f"error: {e}",
                        dry_run=False,
                    )
                ],
            )

    def apply_retention_policies(
        self,
        dry_run: bool = True,
    ) -> int:
        return self._retention.apply_policies(dry_run=dry_run)

    def purge_video(
        self,
        video_id: str,
        dry_run: bool = True,
        force: bool = False,
    ) -> CleanupResult:
        all_types = list(AssetType)
        return self.delete_video_assets(
            video_id, artifact_types=all_types, dry_run=dry_run, force=force
        )


# Module-level default
default_cleanup_engine = CleanupEngine()
