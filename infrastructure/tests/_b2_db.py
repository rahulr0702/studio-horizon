"""Helpers for the B2 database tests (imported by test modules directly)."""

from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def create_legacy_schema(engine) -> None:
    """Create the exact pre-B2 schema captured from the real databases."""
    if engine.dialect.name == "sqlite":
        sql = (FIXTURES / "legacy_schema_pre_b2.sql").read_text(encoding="utf-8")
        raw = engine.raw_connection()
        try:
            raw.driver_connection.executescript(sql)
        finally:
            raw.close()
        return
    sql = (FIXTURES / "legacy_schema_pre_b2_postgres.sql").read_text(encoding="utf-8")
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        cursor.execute(sql)
        raw.commit()
    finally:
        raw.close()
    # The dump clears search_path for its own session; start from clean ones.
    engine.dispose()
