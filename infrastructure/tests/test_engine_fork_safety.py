"""Forked workers get a fresh connection pool (burst test, 2026-11-13).

Celery's prefork children inherited the parent's pooled PostgreSQL connection
(Repository() runs init_db at import, before the fork). Concurrent jobs then
shared one socket and failed with "error with status PGRES_TUPLES_OK and no
message from the libpq" / "tuple index out of range".
"""

from __future__ import annotations

import os

import pytest

from infrastructure.database import models


def test_engine_registers_a_child_hook_that_replaces_the_pool(monkeypatch, tmp_path):
    hooks = []
    monkeypatch.setattr(os, "register_at_fork", lambda **kw: hooks.append(kw["after_in_child"]), raising=False)
    engine = models.create_db_engine(f"sqlite:///{tmp_path / 'fork.db'}")
    with engine.connect():
        pass                                         # parent now holds a pooled connection
    parent_pool = engine.pool
    assert len(hooks) == 1
    hooks[0]()                                       # what the forked child runs
    assert engine.pool is not parent_pool            # child gets its own, empty pool
    engine.dispose()


def test_child_hook_does_not_keep_engines_alive(monkeypatch, tmp_path):
    hooks = []
    monkeypatch.setattr(os, "register_at_fork", lambda **kw: hooks.append(kw["after_in_child"]), raising=False)
    engine = models.create_db_engine(f"sqlite:///{tmp_path / 'gone.db'}")
    engine.dispose()
    del engine
    hooks[0]()                                       # engine collected: hook is a no-op


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork (Linux/CI and the worker image)")
def test_real_fork_child_does_not_share_the_parents_connection(tmp_path):
    engine = models.create_db_engine(f"sqlite:///{tmp_path / 'real.db'}")
    with engine.connect():
        pass
    parent_conn = engine.pool._pool.queue[0] if hasattr(engine.pool, "_pool") else None
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                     # child
        same = parent_conn is not None and hasattr(engine.pool, "_pool") and parent_conn in engine.pool._pool.queue
        os.write(w, b"shared" if same else b"fresh")
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.read(r, 16) == b"fresh"
    engine.dispose()
