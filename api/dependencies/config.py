"""
api/dependencies/config.py

Configuration dependency injection.

Provides FastAPI-compatible dependencies for infrastructure config
and database engine. These are async-safe and use module-level singletons.
"""

from __future__ import annotations

from infrastructure.config import InfrastructureConfig, default_infra_config
from infrastructure.database.models import create_db_engine, init_db

# Module-level engine singleton (initialized on first access)
_db_engine = None


def get_config() -> InfrastructureConfig:
    """Dependency: inject infrastructure configuration."""
    return default_infra_config


async def get_db_engine():
    """
    Dependency: inject SQLAlchemy database engine.

    Lazily initializes the engine and creates tables on first access.
    """
    global _db_engine

    if _db_engine is None:
        cfg = get_config()
        _db_engine = create_db_engine(
            database_url=cfg.DATABASE_URL,
            echo=cfg.DATABASE_ECHO,
        )
        init_db(_db_engine)

    return _db_engine
