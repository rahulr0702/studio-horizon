"""
infrastructure/__init__.py

Shared infrastructure layer for STUDIO-Horizon.

This package provides production-grade persistence, storage management,
caching, fingerprinting, database access, job tracking, and observability
cross-cutting all three pipeline services.

Services import from here rather than implementing their own filesystem
or persistence logic.
"""

from .config import InfrastructureConfig, default_infra_config

__all__ = ["InfrastructureConfig", "default_infra_config"]
