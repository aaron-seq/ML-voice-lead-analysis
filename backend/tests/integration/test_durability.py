"""What the API promises about data: a success means it is stored, a deletion
means it is gone, and nothing is left behind that nobody can reach.

Failures are caused at the database driver or on disk, never by replacing the
service or the repository, so the code under test is the code that ships.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import event

from app.db import session as session_module
from tests.conftest import QUALIFIED_CALL
from tests.integration.test_api import API, create_call


@pytest.fixture
def client(client):
    """Answer with the 500 a real caller would see instead of re-raising."""
    client._transport.raise_server_exceptions = False
    return client


@pytest.fixture
def blobs(settings) -> Path:
    return settings.storage_local_path


def stored(blobs: Path) -> set[str]:
    """Ids of the raw transcripts on disk."""
    return {path.name for path in (blobs / "transcripts").glob("*")}


@contextmanager
def failing_commits() -> Iterator[None]:
    """Every COMMIT fails, as when the database goes away mid-request."""
    target = session_module._engine.sync_engine

    def refuse(connection):
        raise ConnectionError("connection lost during COMMIT")

    event.listen(target, "commit", refuse)
    try:
        yield
    finally:
        event.remove(target, "commit", refuse)


class TestSuccessMeansCommitted:
    """The response used to be sent first and the transaction committed after,
    so a caller could be told "created" about a row that was then lost."""

    def test_create(self, client):
        with failing_commits():
            response = client.post(
                f"{API}/calls", json={"title": "t", "transcript": QUALIFIED_CALL}
            )
        assert response.status_code == 500
        assert client.get(f"{API}/calls").json()["items"] == []

    def test_patch(self, client):
        call_id = create_call(client, title="before")["id"]
        with failing_commits():
            response = client.patch(f"{API}/calls/{call_id}", json={"title": "after"})
        assert response.status_code == 500
        assert client.get(f"{API}/calls/{call_id}").json()["title"] == "before"

    def test_reanalyse(self, client):
        call = create_call(client)
        with failing_commits():
            response = client.post(f"{API}/calls/{call['id']}/reanalyse")
        assert response.status_code == 500
        after = client.get(f"{API}/calls/{call['id']}").json()
        assert after["updated_at"] == call["updated_at"]

    def test_a_failed_delete_keeps_the_transcript(self, client, blobs):
        """The transcript has no other copy: it may only go after the row has."""
        call_id = create_call(client)["id"]
        with failing_commits():
            response = client.delete(f"{API}/calls/{call_id}")
        assert response.status_code == 500
        detail = client.get(f"{API}/calls/{call_id}?include_transcript=true").json()
        assert detail["transcript"] is not None
        assert stored(blobs) == {call_id}

    def test_delete_succeeds_when_only_the_blob_cannot_be_removed(self, client, blobs):
        """The call is gone, which is what was asked for; the leftover is logged."""
        call_id = create_call(client)["id"]
        blob = blobs / "transcripts" / call_id
        blob.unlink()
        blob.mkdir()  # unlink() on a directory fails, for root as well
        assert client.delete(f"{API}/calls/{call_id}").status_code == 204
        assert client.get(f"{API}/calls/{call_id}").status_code == 404
