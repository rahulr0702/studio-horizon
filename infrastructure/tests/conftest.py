"""Database backend fixtures shared by the B2 schema/session tests.

Every test using ``db_url`` runs twice: on a temporary SQLite file and on
PostgreSQL. The PostgreSQL run needs ``HORIZON_TEST_POSTGRES_URL`` pointing at
a server where the user may CREATE/DROP DATABASE, e.g.::

    docker run -d --name reeliq-pgtest -p 127.0.0.1:55433:5432 \
        -e POSTGRES_PASSWORD=reeliq-test-only postgres:16-alpine
    HORIZON_TEST_POSTGRES_URL=postgresql://postgres:reeliq-test-only@127.0.0.1:55433/postgres

Without it the PostgreSQL variants are reported as SKIPPED, not passed.
Each PostgreSQL test gets its own freshly created database, dropped afterwards.
"""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from infrastructure.database.models import create_db_engine, normalize_database_url

PG_ENV = "HORIZON_TEST_POSTGRES_URL"


@pytest.fixture(params=["sqlite", "postgresql"])
def db_url(request, tmp_path):
    if request.param == "sqlite":
        yield f"sqlite:///{(tmp_path / 'b2.db').as_posix()}"
        return

    admin_url = os.getenv(PG_ENV)
    if not admin_url:
        pytest.skip(f"{PG_ENV} not set; PostgreSQL variant not run")
    name = f"reeliq_t_{uuid.uuid4().hex[:12]}"
    admin = create_engine(normalize_database_url(admin_url), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(admin_url).set(database=name).render_as_string(hide_password=False)
    try:
        yield url
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


@pytest.fixture
def make_engine(db_url):
    """Factory for engines on the test database; all disposed at teardown."""
    engines = []

    def factory():
        engine = create_db_engine(db_url)
        engines.append(engine)
        return engine

    yield factory
    for engine in engines:
        engine.dispose()
