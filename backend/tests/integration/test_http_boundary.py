"""What the HTTP layer guarantees whatever a route does: every response is
counted, logged and carries the standard headers."""

from __future__ import annotations

import json
import logging
import re
import socket

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.routers import system
from app.core.errors import StorageError
from app.core.metrics import registry
from app.db import session as session_module
from app.main import BODY_OVERHEAD_BYTES, create_app
from tests.conftest import ADMIN_KEY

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

    def test_a_dependency_failure_keeps_its_code_but_not_its_message(
        self, raising, caplog
    ):
        caplog.set_level(logging.WARNING)
        response = raising.get("/boom/storage")

        assert response.status_code == 502
        assert response.json()["code"] == "storage_error"
        assert "/srv/blobs" not in response.text
        assert "parsed/x" not in response.text
        assert "Failed to read /srv/blobs/x" in caplog.text


class TestReadiness:
    """Unauthenticated, so it says which component failed but not why."""

    def test_the_reason_is_logged_not_returned(self, client, caplog):
        async def failing() -> tuple[bool, str]:
            return False, "AccessDenied: bucket acme-calls"

        caplog.set_level(logging.WARNING)
        client.app.state.blob_store.health = failing
        response = client.get("/health/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "unhealthy"
        assert body["components"] == {
            "database": {"ok": True},
            "storage": {"ok": False},
            "engine": {"ok": True},
        }
        assert "acme-calls" not in response.text
        assert "acme-calls" in caplog.text

    def test_nothing_about_the_deployment_is_returned(self, client, settings):
        for path in ("/health/ready", "/health", "/"):
            body = client.get(path).text
            assert str(settings.storage_local_path) not in body
            assert "environment" not in body


    def test_a_dependency_that_does_not_answer_is_not_ready(self, client, monkeypatch):
        """The probe waited as long as the database did, so it never said 503."""
        pytest.importorskip("asyncpg")
        monkeypatch.setattr(system, "CHECK_TIMEOUT_S", 0.2)
        with socket.create_server(("127.0.0.1", 0)) as silent:
            url = f"postgresql+asyncpg://u@127.0.0.1:{silent.getsockname()[1]}/d"
            monkeypatch.setattr(session_module, "_engine", create_async_engine(url))
            response = client.get("/health/ready")

        assert response.status_code == 503
        assert response.json()["components"] == {
            "database": {"ok": False},
            "storage": {"ok": True},
            "engine": {"ok": True},
        }


class TestKeyBeforeBody:
    """A body is not read, let alone parsed, for a caller without a valid key."""

    @pytest.mark.parametrize("key", [{}, {"X-API-Key": "not-a-real-key"}])
    def test_no_route_reads_it(self, auth_client, key):
        paths = auth_client.get("/api/v1/openapi.json").json()["paths"]
        with_body = [
            (method, path)
            for path, methods in paths.items()
            for method, operation in methods.items()
            if "requestBody" in operation
        ]
        assert len(with_body) >= 4

        for method, path in with_body:
            for content_type in ("application/json", "multipart/form-data; boundary=zz"):
                read = []

                def body(read=read):
                    for _ in range(3):
                        read.append(1)
                        yield b"[],"

                response = auth_client.request(
                    method, path, content=body(),
                    headers={"Content-Type": content_type, **key},
                )
                assert (response.status_code, read) == (401, []), (method, path)

    def test_the_answer_is_the_usual_401(self, auth_client):
        def seen(response) -> tuple:
            """The parts that do not differ between any two requests."""
            headers = dict(response.headers)
            body = response.json()
            assert body.pop("request_id") == headers.pop("x-request-id")
            assert "dur=" in headers.pop("server-timing")
            return response.status_code, body, headers

        registry.reset()
        without_body = auth_client.get("/api/v1/calls", headers=ORIGIN)
        with_body = auth_client.post(
            "/api/v1/calls", content=b"{bad",
            headers={**ORIGIN, "Content-Type": "application/json"},
        )
        assert seen(with_body) == seen(without_body)
        assert seen(with_body)[1]["code"] == "unauthenticated"

        counted = re.findall(r'total\{method="(\w+)",route="(.+?)",status="401"\} 1',
                             registry.render())
        assert {route for _, route in counted} == {counted[0][1]} != {"unmatched"}
        assert sorted(method for method, _ in counted) == ["GET", "POST"]
        registry.reset()

    def test_a_browser_may_still_ask_first(self, auth_client):
        """A preflight request cannot carry the key."""
        response = auth_client.options("/api/v1/calls", headers={
            **ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-api-key,content-type",
        })
        assert response.status_code == 200
        assert response.headers["Access-Control-Allow-Origin"] == ORIGIN["Origin"]

    def test_a_bad_body_is_still_reported_to_a_caller_with_a_key(self, auth_client):
        response = auth_client.post("/api/v1/calls", content=b"{bad", headers={
            "Content-Type": "application/json", "X-API-Key": ADMIN_KEY,
        })
        assert response.status_code == 422


class TestBodyLimit:
    """The limit applies to the bytes received, declared or chunked."""

    LIMIT = 1000 + BODY_OVERHEAD_BYTES

    @pytest.fixture
    def small(self, settings):
        limited = settings.model_copy(
            update={
                "max_upload_bytes": 1000,
                "auth_enabled": True,
                "api_keys": [f"{ADMIN_KEY}:admin"],
            }
        )
        with TestClient(create_app(limited)) as client:
            yield client

    @staticmethod
    def _multipart(size: int) -> tuple[bytes, dict[str, str]]:
        head = (
            b'--zz\r\nContent-Disposition: form-data; name="file"; '
            b'filename="a.txt"\r\n\r\n'
        )
        tail = b"\r\n--zz--\r\n"
        body = head + b"a" * (size - len(head) - len(tail)) + tail
        return body, {"Content-Type": "multipart/form-data; boundary=zz"}

    @staticmethod
    def _json(size: int) -> tuple[bytes, dict[str, str]]:
        head, tail = b'{"title":"t","transcript":"', b'"}'
        body = head + b"a" * (size - len(head) - len(tail)) + tail
        return body, {"Content-Type": "application/json"}

    @pytest.mark.parametrize("chunked", [False, True], ids=["declared", "chunked"])
    @pytest.mark.parametrize(
        ("path", "build"),
        [("/api/v1/calls", _json), ("/api/v1/calls/upload", _multipart)],
        ids=["json", "multipart"],
    )
    def test_the_boundary_is_exact(self, small, path, build, chunked):
        def post(size: int):
            body, headers = build(size)
            chunks = (body[i : i + 65536] for i in range(0, len(body), 65536))
            return small.post(
                path,
                content=chunks if chunked else body,
                headers=headers | ORIGIN | {"X-API-Key": ADMIN_KEY},
            )

        # At the limit the endpoint decides: this transcript alone is too large.
        assert post(self.LIMIT).json()["context"] == {"max_bytes": 1000}

        response = post(self.LIMIT + 1)
        assert response.status_code == 413
        body = response.json()
        assert body["code"] == "payload_too_large"
        assert body["context"] == {"max_bytes": self.LIMIT}
        assert body["request_id"] == response.headers["X-Request-ID"]
        assert response.headers["Access-Control-Allow-Origin"] == ORIGIN["Origin"]
        assert response.headers["X-Content-Type-Options"] == "nosniff"

    def test_a_transcript_just_over_the_limit_gets_the_same_answer(self, small):
        """Over MAX_UPLOAD_BYTES, though the request as a whole is not."""
        key = {"X-API-Key": ADMIN_KEY}
        text = "Rep: Hi.\nProspect: Hi.".ljust(1001)
        for response in (
            small.post(
                "/api/v1/calls/upload", files={"file": ("a.txt", text)}, headers=key
            ),
            small.post(
                "/api/v1/calls", json={"title": "t", "transcript": text}, headers=key
            ),
            small.post("/api/v1/calls/analyse", json={"transcript": text}, headers=key),
        ):
            assert response.status_code == 413
            assert response.json()["code"] == "payload_too_large"
            assert response.json()["context"] == {"max_bytes": 1000}

    def test_a_transcript_at_the_upload_limit_is_accepted(self, small):
        """The framing around a file must not count against the file."""
        response = small.post(
            "/api/v1/calls/upload",
            files={"file": ("a.txt", b"Rep: Hi.\nProspect: Hi.".ljust(1000))},
            data={"title": "t" * 200},
            headers={"X-API-Key": ADMIN_KEY},
        )
        assert response.status_code == 201


class TestAccessLog:
    def test_a_rate_limited_request_names_the_caller(self, settings, capsys):
        limited = settings.model_copy(
            update={
                "auth_enabled": True,
                "api_keys": [f"{ADMIN_KEY}:admin"],
                "rate_limit_per_minute": 1,
                "log_format": "json",
                "log_level": "INFO",
            }
        )
        key = {"X-API-Key": ADMIN_KEY}
        with TestClient(create_app(limited)) as client:
            for expected in (200, 429):
                assert client.get("/api/v1/calls", headers=key).status_code == expected
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        served, refused = [line for line in lines if line["logger"] == "app.access"]
        assert refused["principal"] == served["principal"] != "-"

    def test_a_supplied_request_id_is_kept_up_to_a_length(self, client):
        def echoed(value: str) -> str:
            response = client.get("/health/live", headers={"X-Request-ID": value})
            return response.headers["X-Request-ID"]

        assert echoed("trace-1") == "trace-1"
        assert echoed("x" * 5000) == "x" * 128
