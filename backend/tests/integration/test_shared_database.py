"""Behaviour that only shows when several workers share one database."""

from __future__ import annotations

import asyncio
import logging

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core import rate_limit
from app.core.errors import RateLimitError
from app.core.rate_limit import PostgresRateLimiter
from app.db import session as session_module
from app.db.models import Base
from app.db.session import create_schema, dispose_engine, init_engine
from app.main import create_app
from tests.conftest import TEST_DATABASE_URL, VIEWER_KEY

needs_postgres = pytest.mark.skipif(
    not (TEST_DATABASE_URL or "").startswith("postgresql"),
    reason="needs TEST_DATABASE_URL to point at PostgreSQL",
)


class TestSchemaCreation:
    async def test_workers_starting_together_on_an_empty_database(self, database_url):
        session_module._engine = None
        engine = init_engine(database_url)
        try:
            for _ in range(5):
                async with engine.begin() as connection:
                    await connection.run_sync(Base.metadata.drop_all)
                await asyncio.gather(*(create_schema() for _ in range(8)))
        finally:
            await dispose_engine()


async def _execute(url: str, statement: str) -> object:
    engine = create_async_engine(url)
    async with engine.begin() as connection:
        result = await connection.execute(text(statement))
        value = result.scalar() if result.returns_rows else None
    await engine.dispose()
    return value


@pytest.fixture
def fallback_warnings(caplog):
    # An app built by an earlier test leaves the root logger at its own level.
    caplog.set_level(logging.WARNING)
    return lambda: [r for r in caplog.records if r.name == rate_limit.logger.name]


async def _outcomes(checks) -> tuple[int, list[RateLimitError]]:
    """How many checks were allowed, and the refusals."""
    results = await asyncio.gather(*checks, return_exceptions=True)
    refused = [r for r in results if isinstance(r, RateLimitError)]
    assert all(r is None or r in refused for r in results), results
    return results.count(None), refused


@needs_postgres
class TestSharedRateLimit:
    @pytest.fixture
    async def limiters(self, database_url):
        """Two workers' limiters. Built per test, so each has its own pool."""
        await _execute(database_url, "DROP TABLE IF EXISTS rate_limits")
        built = []

        async def build(limit: int) -> list[PostgresRateLimiter]:
            built.extend(PostgresRateLimiter(limit, database_url) for _ in range(2))
            await asyncio.gather(*(limiter.create_table() for limiter in built))
            return built

        yield build
        for limiter in built:
            await limiter.close()
        await _execute(database_url, "DROP TABLE IF EXISTS rate_limits")

    async def test_two_workers_admit_exactly_one_budget(
        self, limiters, fallback_warnings
    ):
        first, second = await limiters(50)
        allowed, refused = await _outcomes(
            limiter.check("p") for _ in range(50) for limiter in (first, second)
        )
        assert allowed == 50
        assert all(1 <= r.context["retry_after_seconds"] <= 60 for r in refused)
        # Without this the test could pass on two in-process budgets.
        assert not fallback_warnings()

    async def test_an_existing_table_needs_no_right_to_create_one(self, limiters):
        """PostgreSQL checks that right before IF NOT EXISTS. A read-only
        transaction refuses CREATE TABLE in the same way."""
        limiter, _ = await limiters(1)

        @event.listens_for(limiter._engine.sync_engine, "connect")
        def read_only(connection, _):
            connection.cursor().execute("SET default_transaction_read_only = on")

        await limiter._engine.dispose()
        await limiter.create_table()

    async def test_budgets_are_per_principal(self, limiters):
        first, second = await limiters(1)
        await first.check("alice")
        await second.check("bob")

    async def test_the_window_rolls(self, limiters, database_url):
        """One old hit frees one slot, where a fixed window would free all."""
        first, second = await limiters(3)
        await _outcomes(first.check("p") for _ in range(3))
        await _execute(
            database_url, "UPDATE rate_limits SET hits[3] = now() - interval '61 s'"
        )
        allowed, _ = await _outcomes(second.check("p") for _ in range(3))
        assert allowed == 1

    async def test_the_wait_is_until_the_oldest_hit_expires(self, limiters, database_url):
        first, second = await limiters(2)
        await _outcomes(first.check("p") for _ in range(2))
        await _execute(
            database_url, "UPDATE rate_limits SET hits[2] = now() - interval '50 s'"
        )
        with pytest.raises(RateLimitError) as exc:
            await second.check("p")
        assert 9 <= exc.value.context["retry_after_seconds"] <= 10

    def test_requests_that_fail_are_counted(self, settings):
        """A 404 rolls back the request's session, which must not undo the count."""
        url = settings.database_url
        asyncio.run(_execute(url, "DROP TABLE IF EXISTS rate_limits"))
        shared = settings.model_copy(
            update={
                "auth_enabled": True,
                "api_keys": [f"{VIEWER_KEY}:viewer"],
                "rate_limit_backend": "postgres",
                "rate_limit_per_minute": 3,
            }
        )
        with TestClient(create_app(shared), headers={"X-API-Key": VIEWER_KEY}) as client:
            responses = [client.get("/api/v1/calls/nope") for _ in range(4)]

        assert [r.status_code for r in responses] == [404, 404, 404, 429]
        assert 1 <= int(responses[-1].headers["Retry-After"]) <= 60
        counted = asyncio.run(_execute(url, "SELECT cardinality(hits) FROM rate_limits"))
        assert counted == 3, "in the database, not by the fallback"
        asyncio.run(_execute(url, "DROP TABLE rate_limits"))


class TestFallback:
    """With the database unavailable, each worker limits on its own."""

    @pytest.fixture(autouse=True)
    def driver(self):
        pytest.importorskip("asyncpg")

    async def _assert_falls_back(self, port: int, fallback_warnings) -> None:
        limiter = PostgresRateLimiter(2, f"postgresql+asyncpg://u@127.0.0.1:{port}/d")
        for _ in range(2):
            await limiter.check("p")
        with pytest.raises(RateLimitError):
            await limiter.check("p")
        await limiter.close()
        assert len(fallback_warnings()) == 1, "one a minute, not one a request"

    async def test_nothing_is_listening(self, unused_tcp_port, fallback_warnings):
        await self._assert_falls_back(unused_tcp_port, fallback_warnings)

    async def test_the_server_does_not_answer(self, monkeypatch, fallback_warnings):
        monkeypatch.setattr(rate_limit, "TIMEOUT_S", 0.05)

        async def silent(reader, writer):
            await reader.read()
            writer.close()

        server = await asyncio.start_server(silent, "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            await self._assert_falls_back(port, fallback_warnings)
