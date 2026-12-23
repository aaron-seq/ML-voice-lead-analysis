"""Async engine and session management."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.models import Base

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None

# Held to the end of a transaction that creates tables, because looking for a table
# and creating it are two steps: of several workers starting on an empty database,
# one could fail and stop. For PostgreSQL; the number is arbitrary.
SCHEMA_LOCK = "SELECT pg_advisory_xact_lock(724139041)"


def _engine_kwargs(url: str, echo: bool) -> dict:
    kwargs: dict = {"echo": echo, "future": True}
    if url.startswith("sqlite"):
        # SQLite has no server-side pool to manage, and the default
        # NullPool/StaticPool interplay differs from Postgres. Leave pooling
        # to the driver and only configure what applies.
        kwargs["connect_args"] = {"timeout": 30}
    else:
        kwargs.update(
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,  # survives a database restart or idle timeout
            pool_recycle=1800,
        )
        if "+asyncpg" in url:
            # date() truncates in the session's zone, so without this the
            # analytics trend moves calls to another day on a server that is
            # not configured for UTC.
            kwargs["connect_args"] = {"server_settings": {"timezone": "UTC"}}
    return kwargs


def init_engine(url: str, echo: bool = False) -> AsyncEngine:
    """Create the process-wide engine. Idempotent."""
    global _engine, _sessionmaker
    if _engine is not None:
        return _engine

    if url.startswith("sqlite") and ":memory:" not in url:
        # Fail loudly at startup rather than on the first write.
        db_path = Path(url.split("///", 1)[-1])
        db_path.parent.mkdir(parents=True, exist_ok=True)

    _engine = create_async_engine(url, **_engine_kwargs(url, echo))
    _sessionmaker = async_sessionmaker(
        _engine, class_=AsyncSession, expire_on_commit=False
    )
    logger.info("Database engine initialised", extra={"dialect": _engine.dialect.name})
    return _engine


async def create_schema() -> None:
    """Create tables if absent.

    Adequate for SQLite and first-run Postgres. Schema *changes* against a
    populated database should go through Alembic -- see docs/OPERATIONS.md.
    """
    engine = _require_engine()
    is_postgres = engine.dialect.name == "postgresql"
    async with engine.begin() as connection:
        lock = SCHEMA_LOCK if is_postgres else "BEGIN IMMEDIATE"
        await connection.exec_driver_sql(lock)
        await connection.run_sync(Base.metadata.create_all)
    if is_postgres:
        await _drop_audit_foreign_key(engine)


async def _drop_audit_foreign_key(engine: AsyncEngine) -> None:
    """Stop an existing database from blanking the audit log.

    Tables created by 1.0 have a foreign key that sets ``audit_events.call_id``
    to NULL when the call is deleted, and ``create_all`` never alters a table.
    SQLite does not enforce foreign keys, so it was never affected.
    """
    async with engine.connect() as connection:
        keys = await connection.run_sync(
            lambda sync: inspect(sync).get_foreign_keys("audit_events")
        )
    if not keys:
        return
    try:
        async with engine.begin() as connection:
            # Do not hang startup, or queue writers, behind a running backup.
            await connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            await connection.execute(text(
                "ALTER TABLE audit_events "
                "DROP CONSTRAINT IF EXISTS audit_events_call_id_fkey"
            ))
    except DBAPIError as exc:
        logger.warning(
            "Could not drop audit_events_call_id_fkey, so the audit log will lose "
            "the ids of deleted calls. See docs/OPERATIONS.md: %s", exc.orig,
        )


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _sessionmaker = None


def _require_engine() -> AsyncEngine:
    if _engine is None:
        raise RuntimeError("Database engine not initialised; call init_engine() first")
    return _engine


@asynccontextmanager
async def session_scope() -> AsyncIterator[AsyncSession]:
    """Transactional session. Commits on success, rolls back on failure."""
    if _sessionmaker is None:
        raise RuntimeError("Database engine not initialised; call init_engine() first")
    session = _sessionmaker()
    try:
        yield session
        await session.commit()
    except BaseException:
        await session.rollback()
        raise
    finally:
        await session.close()


async def get_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency."""
    async with session_scope() as session:
        yield session


async def check_health() -> tuple[bool, str]:
    try:
        engine = _require_engine()
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True, engine.dialect.name
    except Exception as exc:
        return False, str(exc)
