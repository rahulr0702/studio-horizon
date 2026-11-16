"""PostgreSQL always uses psycopg2, and SQLAlchemy stays on the 2.0 line.

Regression (Compose verification, 2026-11-13): requirements allowed
SQLAlchemy 2.1, which changed the default driver for ``postgresql://`` to
psycopg (v3). Only psycopg2 is installed, so a freshly built image failed at
startup with ``No module named 'psycopg'``. Host tests passed because the host
environment still had 2.0.x.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import sqlalchemy
from packaging.requirements import Requirement
from packaging.version import Version
from sqlalchemy.engine.url import make_url

from infrastructure.database.models import create_db_engine, normalize_database_url

REPO = Path(__file__).resolve().parents[2]


def _requirement(name: str) -> Requirement:
    for raw in (REPO / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line and Requirement(line).name.lower() == name:
            return Requirement(line)
    raise AssertionError(f"{name} not in requirements.txt")


@pytest.mark.parametrize("url", [
    "postgresql://u:p@db:5432/app",
    "postgres://u:p@db:5432/app",
])
def test_plain_postgres_urls_select_psycopg2(url):
    assert make_url(normalize_database_url(url)).drivername == "postgresql+psycopg2"


def test_engine_for_a_plain_url_uses_psycopg2_without_connecting():
    engine = create_db_engine("postgresql://u:p@127.0.0.1:1/app")  # never connected
    try:
        assert engine.dialect.driver == "psycopg2"
    finally:
        engine.dispose()


def test_credentials_and_query_survive_normalisation():
    url = "postgresql://user:p%40ss%3Aw0rd@db:6543/app?sslmode=require"
    normalised = make_url(normalize_database_url(url))
    assert normalised.password == "p@ss:w0rd"
    assert (normalised.host, normalised.port, normalised.database) == ("db", 6543, "app")
    assert normalised.query == {"sslmode": "require"}


@pytest.mark.parametrize("url", [
    "postgresql+psycopg2://u:p@db/app",
    "postgresql+psycopg://u:p@db/app",       # an explicit choice is respected
    "sqlite:///tmp/x.db",
    "sqlite://",
])
def test_explicit_drivers_and_other_engines_are_untouched(url):
    assert normalize_database_url(url) == url


def test_sqlalchemy_constraint_excludes_2_1():
    spec = _requirement("sqlalchemy").specifier
    assert Version("2.0.51") in spec
    for blocked in ("2.1.0", "2.1.8", "3.0.0"):
        assert Version(blocked) not in spec, blocked


def test_installed_sqlalchemy_satisfies_the_constraint():
    assert Version(sqlalchemy.__version__) in _requirement("sqlalchemy").specifier


def test_psycopg2_is_required_and_importable():
    assert _requirement("psycopg2-binary").name == "psycopg2-binary"
    import psycopg2  # noqa: F401  - must import in this environment


def test_compose_database_url_names_psycopg2():
    compose = (REPO / "docker-compose.yml").read_text(encoding="utf-8")
    urls = re.findall(r'HORIZON_DATABASE_URL:\s*"([^"]+)"', compose)
    assert urls and all(u.startswith("postgresql+psycopg2://") for u in urls), urls
