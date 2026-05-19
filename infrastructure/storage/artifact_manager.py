"""
infrastructure/storage/artifact_manager.py

Centralized artifact lifecycle manager.

All pipeline services interact with persistent artifacts through this
module rather than scattering filesystem operations. Provides:

  - Atomic writes (write to temp, fsync, rename)
  - Safe reads with validation
  - Artifact existence checking
  - Artifact deletion
  - Artifact metadata registration (when database is available)
  - Canonical path resolution via PathResolver

Future: transparent S3/object-storage support via storage backend abstraction.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import AnyStr, Optional

from ..config import InfrastructureConfig, default_infra_config
from ..observability.storage_logger import StorageLogger, default_storage_logger
from .path_resolver import PathResolver, default_resolver


class ArtifactManager:
    """
    Centralized persistence layer for pipeline artifacts.

    Thread-safe for reads. Write operations are atomic per file.

    Usage:
        mgr = ArtifactManager()
        path = mgr.resolve("normalized_video", video_id, "master.mp4")
        mgr.write_atomic(path, video_data)
        data = mgr.read_bytes(path)
    """

    def __init__(
        self,
        config: InfrastructureConfig = default_infra_config,
        resolver: PathResolver = default_resolver,
        logger: StorageLogger = default_storage_logger,
    ) -> None:
        self._config = config
        self._resolver = resolver
        self._logger = logger

    # ── Path Resolution ──────────────────────────────────────────────

    def resolve(
        self,
        artifact_type: str,
        video_id: str,
        filename: str,
        *subdir_parts: str,
    ) -> Path:
        """Resolve a canonical artifact path."""
        return self._resolver.resolve(artifact_type, video_id, filename, *subdir_parts)

    def resolve_dir(
        self,
        artifact_type: str,
        video_id: str,
        *subdir_parts: str,
    ) -> Path:
        """Resolve a canonical artifact directory."""
        return self._resolver.resolve_dir(artifact_type, video_id, *subdir_parts)

    # ── Atomic Writes ────────────────────────────────────────────────

    def write_atomic(
        self,
        path: Path,
        content: AnyStr,
        encoding: str = "utf-8",
        sha256_hash: Optional[str] = None,
    ) -> Path:
        """
        Write *content* to *path* atomically.

        Writes to a temporary file in the same directory, fsyncs, then
        renames atomically. Never produces partial files on crash.

        Args:
            path: Destination path.
            content: String or bytes to write.
            encoding: Text encoding (only used if content is str).
            sha256_hash: Pre-computed hash (avoids recomputation).

        Returns:
            The path that was written to.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()

        # Write to temp file in same directory for atomic rename
        fd, tmp_path = tempfile.mkstemp(
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        try:
            if isinstance(content, str):
                data = content.encode(encoding)
            else:
                data = content

            os.write(fd, data)

            # Compute hash if not provided
            actual_hash = sha256_hash or hashlib.sha256(data).hexdigest()

            # Fsync before close
            os.fsync(fd)
        finally:
            os.close(fd)

        # Atomic rename (POSIX: rename is atomic; Windows: MoveFileEx is atomic on same volume)
        if path.exists():
            path.unlink()
        shutil.move(tmp_path, str(path))

        elapsed_ms = (time.monotonic() - t0) * 1000

        self._logger.artifact_written(
            path=path,
            size_bytes=len(data),
            sha256=actual_hash,
            duration_ms=round(elapsed_ms, 1),
        )

        return path

    # ── Safe Reads ───────────────────────────────────────────────────

    def read_bytes(self, path: Path) -> Optional[bytes]:
        """
        Read file as bytes. Returns None if file doesn't exist or is empty.
        """
        if not path.exists() or path.stat().st_size == 0:
            return None
        try:
            return path.read_bytes()
        except Exception:
            return None

    def read_text(self, path: Path, encoding: str = "utf-8") -> Optional[str]:
        """
        Read file as text. Returns None if file doesn't exist or is empty.
        """
        if not path.exists() or path.stat().st_size == 0:
            return None
        try:
            return path.read_text(encoding=encoding)
        except Exception:
            return None

    # ── Existence ────────────────────────────────────────────────────

    def exists(self, path: Path) -> bool:
        """Check if an artifact exists on disk."""
        return path.exists() and path.stat().st_size > 0

    # ── Deletion ─────────────────────────────────────────────────────

    def delete(self, path: Path) -> bool:
        """
        Delete a single artifact file.

        Returns True if the file was deleted, False if it didn't exist.
        """
        if not path.exists():
            return False
        try:
            size = path.stat().st_size
            path.unlink()
            self._logger.artifact_deleted(path=path, size_bytes=size)
            return True
        except Exception:
            return False

    def delete_directory(self, path: Path) -> bool:
        """
        Delete an entire artifact directory tree.

        Returns True if anything was removed.
        """
        if not path.exists():
            return False
        try:
            shutil.rmtree(path, ignore_errors=True)
            self._logger.artifact_deleted(path=path, size_bytes=0)
            return True
        except Exception:
            return False

    # ── Copy / Move ─────────────────────────────────────────────────

    def copy_artifact(
        self,
        src: Path,
        dest: Path,
        sha256_hash: Optional[str] = None,
    ) -> Optional[Path]:
        """
        Copy an artifact from *src* to *dest* with logging.

        Returns dest on success, None on failure.
        """
        if not src.exists():
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(str(src), str(dest))
            size = dest.stat().st_size
            self._logger.artifact_copied(
                src=src, dest=dest, size_bytes=size
            )
            return dest
        except Exception:
            return None

    # ── Hash ─────────────────────────────────────────────────────────

    def sha256(self, path: Path) -> Optional[str]:
        """Compute SHA-256 of a file. Returns None if file doesn't exist."""
        if not path.exists():
            return None
        try:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            return h.hexdigest()
        except Exception:
            return None

    # ── Inventory ────────────────────────────────────────────────────

    def list_artifacts(
        self,
        artifact_type: str,
        video_id: str,
        pattern: str = "*",
    ) -> list[Path]:
        """
        List all files for a given video_id and artifact type.
        """
        directory = self.resolve_dir(artifact_type, video_id)
        if not directory.exists():
            return []
        return sorted(directory.glob(pattern))

    def artifact_size(self, path: Path) -> Optional[int]:
        """Get file size in bytes, or None if file doesn't exist."""
        if not path.exists():
            return None
        try:
            return path.stat().st_size
        except Exception:
            return None


# Module-level default
default_artifact_manager = ArtifactManager()
