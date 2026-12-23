"""One request budget shared by every worker, kept in the service's PostgreSQL.

Chosen with ``RATE_LIMIT_BACKEND=postgres``. The window is the in-process
limiter's: exact, rolling, 60 seconds, with refused requests not counted.
docs/adr/0007 records the alternatives and the reason for the fallback.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.security import SlidingWindowRateLimiter, rate_limit_exceeded
from app.db.session import SCHEMA_LOCK

logger = logging.getLogger(__name__)

# Longer than any healthy check, including one queued behind a burst on a busy
# worker: giving up early would admit more than the limit.
TIMEOUT_S = 2.0
_WARNING_INTERVAL_S = 60.0

# Unlogged: skipping the write-ahead log makes this cheap, and all a crash
# loses is the last minute of counts.
_CREATE = (
    "CREATE UNLOGGED TABLE rate_limits ("
    "principal_id text PRIMARY KEY, hits timestamptz[] NOT NULL)"
)

# ``hits`` is newest first and at most ``limit`` long, so its last slot holds
# the request that has to age out before another is allowed. The row lock
# serialises workers, and clock_timestamp(), unlike now(), is read after the
# lock is granted. No row comes back when the request is refused.
_TAKE = text("""
    INSERT INTO rate_limits AS r (principal_id, hits)
    VALUES (:principal, ARRAY[clock_timestamp()])
    ON CONFLICT (principal_id) DO UPDATE
       SET hits = (clock_timestamp() || r.hits)[1:CAST(:limit AS int)]
     WHERE r.hits[CAST(:limit AS int)] IS NULL
        OR r.hits[CAST(:limit AS int)] <= clock_timestamp() - interval '60 seconds'
    RETURNING 1
""")
_WAIT = text("""
    SELECT 60 + extract(epoch FROM hits[CAST(:limit AS int)] - clock_timestamp())
      FROM rate_limits WHERE principal_id = :principal
""")


class PostgresRateLimiter:
    """Enforces the limit across workers, or per worker while the database is
    unavailable."""

    def __init__(self, limit_per_minute: int, database_url: str) -> None:
        self._limit = limit_per_minute
        # A pool of its own, for two reasons. The count must survive a request
        # that rolls back its session. And a burst of refused requests must not
        # use up the connections the admitted ones need.
        self._engine = create_async_engine(
            database_url, isolation_level="AUTOCOMMIT", pool_size=3, max_overflow=0
        )
        self._fallback = SlidingWindowRateLimiter(limit_per_minute)
        self._warned_at = -math.inf

    async def create_table(self) -> None:
        engine = self._engine.execution_options(isolation_level="READ COMMITTED")
        async with engine.begin() as connection:
            await connection.exec_driver_sql(SCHEMA_LOCK)
            # Looked up first, because IF NOT EXISTS needs the right to create
            # tables even when there is nothing to create.
            exists = text("SELECT to_regclass('rate_limits') IS NOT NULL")
            if not await connection.scalar(exists):
                await connection.exec_driver_sql(_CREATE)

    async def close(self) -> None:
        await self._engine.dispose()

    async def check(self, principal_id: str) -> None:
        if self._limit <= 0:
            return

        params = {"principal": principal_id, "limit": self._limit}
        try:
            async with (
                asyncio.timeout(TIMEOUT_S),
                self._engine.connect() as connection,
            ):
                if (await connection.execute(_TAKE, params)).first():
                    return
                wait_s = await connection.scalar(_WAIT, params)
        except Exception as exc:
            self._warn(exc)
            await self._fallback.check(principal_id)
            return
        # Outside the try, or a refusal would be taken for a failure.
        raise rate_limit_exceeded(self._limit, float(wait_s or 0))

    def _warn(self, exc: Exception) -> None:
        now = time.monotonic()
        if now - self._warned_at >= _WARNING_INTERVAL_S:
            self._warned_at = now
            logger.warning(
                "Shared rate limit unavailable, limiting per worker: %s: %s",
                type(exc).__name__, exc,
            )
