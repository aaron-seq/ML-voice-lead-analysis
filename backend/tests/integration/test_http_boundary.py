"""What the HTTP layer guarantees whatever a route does: every response is
counted, logged and carries the standard headers."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from app.core.errors import StorageError
from app.core.metrics import registry
from app.main import create_app

ORIGIN = {"Origin": "http://localhost:3000"}


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def raising(app):
    """A client for an app with one route per kind of failure."""

    @app.get("/boom/{kind}")
    async def boom(kind: str):
        if kind == "storage":
            raise StorageError("Failed to read /srv/blobs/x", key="parsed/x")
        raise RuntimeError("password=hunter2")

    with TestClient(app) as client:
        registry.reset()
        yield client
        registry.reset()


class TestUnhandledExceptions:
    def test_the_response_carries_the_standard_headers(self, raising):
        response = raising.get("/boom/bug", headers={**ORIGIN, "X-Request-ID": "abc"})

        assert response.status_code == 500
        assert response.json()["code"] == "internal_error"
        assert response.json()["request_id"] == "abc"
        assert "hunter2" not in response.text
        assert response.headers["X-Request-ID"] == "abc"
        assert "Server-Timing" in response.headers
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Access-Control-Allow-Origin"] == ORIGIN["Origin"]

    def test_it_is_counted_and_logged(self, raising, caplog):
        caplog.set_level(logging.INFO)
        raising.get("/boom/bug")

        assert (
            'callsense_http_requests_total{method="GET",route="/boom/{kind}",'
            'status="500"} 1'
        ) in registry.render()
        access = [r for r in caplog.records if r.name == "app.access"]
        assert [r.status for r in access] == [500]
        # The traceback is logged once, by the exception handler.
        assert [r.message for r in caplog.records if r.exc_info] == [
            "Unhandled exception on /boom/bug"
        ]
