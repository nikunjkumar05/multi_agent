"""Shared pytest configuration for the ``tests/`` suite.

The application keeps several process-wide singletons that are bound to the
event loop that first used them:

* ``core.redis_client._redis_client``   — the shared Redis client
* ``core.node_events._broadcaster_cache`` / ``_cached_redis``
* ``core.db._db``                        — the shared async DB handle
* ``agent.topologies.builder.checkpointer``

Under pytest each async test runs in a *fresh* event loop, but a singleton
created in a previous test still points at the previous (now closed) loop.
Awaiting such an object can never make progress, so the test blocks forever.
That is why a test can pass on its own yet hang the suite when it runs after
another test.

Two more things handled here:

1. Redis never runs during tests, and redis-py's async client retries a
   refused connection three times with exponential backoff (~4s).  With a
   dozen ``emit_event()`` calls per task that silently adds ~45s *per test*.
   The publisher is therefore stubbed out: recorded events would be dropped
   anyway since Redis is never available in CI.

2. The lazily created aiosqlite connection is closed on the loop that owns
   it, otherwise the worker thread raises "Event loop is closed" at teardown.
"""

from unittest.mock import AsyncMock

import pytest

from core.config import settings


@pytest.fixture(autouse=True)
async def _isolate_app_singletons(monkeypatch):
    """Give every test fresh, loop-safe singletons and a local SQLite DB."""
    import core.db
    import core.events
    import core.node_events
    import core.redis_client
    from agent.topologies import builder

    # Ignore the developer's .env DATABASE_URL: tests must not depend on an
    # external PostgreSQL server.  CI runs without DATABASE_URL and uses SQLite.
    monkeypatch.setattr(settings, "database_url", None, raising=False)

    # Same for Redis: the .env default uses the Docker service hostname
    # ("redis"), whose DNS lookup can hang for minutes on non-Docker hosts.
    monkeypatch.setattr(settings, "redis_url", "redis://localhost:6379/0", raising=False)

    # Event publishing would burn ~4s of connection retries per emit.
    # Stub it out — publishing is fire-and-forget logging, not product logic.
    monkeypatch.setattr(
        core.events.EventBroadcaster, "publish", AsyncMock(return_value=None)
    )

    # Drop loop-bound singletons so each test binds its own event loop.
    monkeypatch.setattr(core.redis_client, "_redis_client", None, raising=False)
    monkeypatch.setattr(core.node_events, "_broadcaster_cache", None, raising=False)
    monkeypatch.setattr(core.node_events, "_cached_redis", None, raising=False)
    monkeypatch.setattr(core.db, "_db", None, raising=False)
    monkeypatch.setattr(builder, "checkpointer", None, raising=False)

    yield

    # Close the aiosqlite connection / pools on THIS test's event loop so the
    # worker thread does not try to deliver results to a closed loop later.
    await core.db.close_db()
