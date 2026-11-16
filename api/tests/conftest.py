"""
api/tests/conftest.py

Test fixtures for the API module.
"""

from __future__ import annotations

from typing import Any, Generator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.app import create_app


@pytest.fixture
def app() -> FastAPI:
    """Create a fresh FastAPI app instance for testing."""
    return create_app()


# The browser client always sends this header (frontend/src/lib/api.js); the
# default test client mirrors it. CSRF rejection is tested with raw clients.
WEB_HEADERS = {"X-ReelIQ-Client": "web"}
TEST_PASSWORD = "correct horse battery staple"


@pytest.fixture
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """A signed-in browser client (``client.user`` is the account).

    Job/clip/artifact routes require a session since B2 stage 4, so the
    default client is signed in; use ``anon_client`` for signed-out checks.
    """
    with TestClient(app, headers=WEB_HEADERS) as c:
        c.user = register(c)
        yield c


@pytest.fixture
def anon_client(app: FastAPI) -> Generator[TestClient, None, None]:
    """Signed out, but sends the CSRF header like the real frontend."""
    with TestClient(app, headers=WEB_HEADERS) as c:
        yield c


@pytest.fixture
def raw_client(app: FastAPI) -> Generator[TestClient, None, None]:
    """A client that sends no CSRF header (simulates a hostile cross-site page)."""
    with TestClient(app) as c:
        yield c


_counter = {"n": 0}


def unique_email(prefix: str = "user") -> str:
    _counter["n"] += 1
    import uuid

    return f"{prefix}{_counter['n']}-{uuid.uuid4().hex[:6]}@example.com"


def register(client: TestClient, email: str | None = None,
             password: str = TEST_PASSWORD, **extra) -> dict:
    body = {"email": email or unique_email(), "password": password,
            "accept_terms": True, **extra}
    response = client.post("/api/v1/auth/register", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def make_admin(user_id: str) -> None:
    """Operator action (no API can do this): flip is_admin in the database."""
    from sqlalchemy import text

    from infrastructure.database.repository import default_repository

    with default_repository.engine.begin() as conn:
        conn.execute(text("UPDATE users SET is_admin = :t WHERE id = :u"),
                     {"t": True, "u": user_id})


@pytest.fixture
def user_client(app: FastAPI) -> Generator[TestClient, None, None]:
    """A signed-in browser client."""
    with TestClient(app, headers=WEB_HEADERS) as c:
        c.user = register(c)
        yield c


@pytest.fixture
def sample_health_response() -> dict[str, Any]:
    return {
        "status": "healthy",
        "version": "1.0.0",
    }
