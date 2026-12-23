"""Behaviour that only shows when several workers share one PostgreSQL."""

from __future__ import annotations

import asyncio

import pytest

from app.db import session as session_module
from app.db.models import Base
from app.db.session import create_schema, dispose_engine, init_engine
from tests.conftest import TEST_DATABASE_URL

pytestmark = pytest.mark.skipif(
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
