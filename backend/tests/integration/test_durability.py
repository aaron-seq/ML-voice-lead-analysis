"""What the API promises about data: a success means it is stored, a deletion
means it is gone, and nothing is left behind that nobody can reach.

Failures are caused at the database driver or on disk, never by replacing the
service or the repository, so the code under test is the code that ships.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import delete, event, text

from app.analysis.engine import AnalysisEngine
from app.db import session as session_module
from app.db.models import CallRecord
from app.db.repository import CallRepository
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


TIMED = """{"segments": [
    {"speaker": "Rep", "start": 0, "end": 5, "text": "How do you handle this today?"},
    {"speaker": "Prospect", "start": 6, "end": %s, "text": "Badly. We have budget."}
]}"""


class TestNothingIsLeftBehind:
    """A stored transcript without a row cannot be found or deleted by anyone.
    Refused input used to leave one on PostgreSQL."""

    def test_no_transcript_remains_when_the_row_cannot_be_written(self, client, blobs):
        with failing_commits():
            client.post(
                f"{API}/calls", json={"title": "t", "transcript": QUALIFIED_CALL}
            )
        assert stored(blobs) == set()

    @pytest.mark.parametrize("field", ["title", "owner"])
    def test_nul_is_refused_before_anything_is_stored(self, client, blobs, field):
        call_id = create_call(client)["id"]
        bad = {"title": "t", field: "a\x00b"}
        file = {"file": ("a.txt", QUALIFIED_CALL.encode(), "text/plain")}

        for response in (
            client.post(f"{API}/calls", json={"transcript": QUALIFIED_CALL, **bad}),
            client.post(f"{API}/calls/upload", files=file, data=bad),
            client.patch(f"{API}/calls/{call_id}", json=bad),
        ):
            assert response.status_code == 422
            assert response.json()["context"]["errors"][0]["field"] == field
        assert stored(blobs) == {call_id}

    @pytest.mark.parametrize("field", ["search", "owner"])
    def test_nul_in_a_filter_is_refused(self, client, field):
        response = client.get(f"{API}/calls", params={field: "\x00"})
        assert response.status_code == 422

    def test_nul_in_an_export_filter_is_refused(self, client):
        response = client.get(f"{API}/export/calls.csv", params={"owner": "\x00"})
        assert response.status_code == 422

    def test_nul_in_an_id_and_a_page_beyond_64_bits_are_refused(self, client):
        assert client.get(f"{API}/calls/%00").status_code == 422
        assert client.get(f"{API}/calls?page=100000000000000000000").status_code == 422

    @pytest.mark.parametrize("value", ["Infinity", "1e999", '"inf"', "NaN", "-5"])
    def test_an_impossible_timing_is_stored_as_none(self, client, value):
        """PostgreSQL's JSON has no Infinity or NaN."""
        response = client.post(
            f"{API}/calls", json={"title": "t", "transcript": TIMED % value}
        )
        assert response.status_code == 201
        call = client.get(
            f"{API}/calls/{response.json()['id']}?include_transcript=true"
        ).json()
        assert call["transcript"]["segments"][1]["end_s"] is None

    def test_a_result_that_cannot_be_stored_leaves_a_failed_call(self, client, blobs):
        """Not one that is pending for ever."""
        (blobs / "parsed").write_text("a file where a directory should be")
        response = client.post(
            f"{API}/calls", json={"title": "t", "transcript": QUALIFIED_CALL}
        )
        assert response.status_code == 502
        [call] = client.get(f"{API}/calls").json()["items"]
        assert call["status"] == "failed"
        assert call["lead_score"] is None
        assert stored(blobs) == {call["id"]}


@pytest.mark.parametrize(("method", "path", "body"), [
    ("PATCH", "", {"title": "new"}), ("POST", "/reanalyse", None),
])
def test_losing_a_race_with_a_delete_is_a_404(client, monkeypatch, method, path, body):
    """The row goes between being read and being written."""
    call = create_call(client)
    read = CallRepository._require
    reads = []

    async def read_then_lose_it(self, call_id):
        record = await read(self, call_id)
        reads.append(call_id)
        if len(reads) == 2:  # The first is the check that the call exists.
            async with session_module.session_scope() as other:
                await other.execute(delete(CallRecord).where(CallRecord.id == call_id))
        return record

    monkeypatch.setattr(CallRepository, "_require", read_then_lose_it)
    response = client.request(method, f"{API}/calls/{call['id']}{path}", json=body)
    assert (response.status_code, len(reads)) == (404, 2)


class TestFailureMessages:
    """`error` is stored and shown to every viewer. SECURITY.md promises that
    internal exception messages never reach a client."""

    def test_a_rejected_transcript_says_why(self, client):
        client.post(f"{API}/calls", json={"title": "t", "transcript": "[inaudible]"})
        [call] = client.get(f"{API}/calls").json()["items"]
        assert call["error"] == "Transcript contains no usable text after cleaning"

    def test_an_internal_error_is_logged_but_not_repeated(self, client, blobs, caplog):
        caplog.set_level("ERROR")
        (blobs / "parsed").write_text("a file where a directory should be")
        response = client.post(
            f"{API}/calls", json={"title": "t", "transcript": QUALIFIED_CALL}
        )
        assert str(blobs) not in response.text
        [call] = client.get(f"{API}/calls").json()["items"]
        assert "internal error" in call["error"]
        assert str(blobs) not in call["error"]
        # The operator still gets the cause, tied to the call.
        assert any(
            call["id"] in message and str(blobs) in message for message in caplog.messages
        )

    def test_reanalyse_does_not_repeat_it_either(self, client):
        class BrokenAnalyzer:
            name = "broken"

            def score_text(self, text: str) -> float:
                raise RuntimeError("cannot load /srv/models/private.bin")

        call = create_call(client)
        client.app.state.engine = AnalysisEngine(BrokenAnalyzer())
        assert client.post(f"{API}/calls/{call['id']}/reanalyse").status_code == 500
        after = client.get(f"{API}/calls/{call['id']}").json()
        assert after["status"] == "failed"
        assert "/srv/models" not in after["error"]


class TestAuditTrail:
    @staticmethod
    def events(client, call_id: str) -> list[tuple[str, dict]]:
        """This call's events, oldest first."""
        log = client.get(f"{API}/audit").json()
        return [
            (e["action"], e["detail"]) for e in reversed(log) if e["call_id"] == call_id
        ]

    def test_an_edit_records_which_fields_changed_but_not_their_values(self, client):
        call_id = create_call(client, title="Acme", owner="alice")["id"]
        edit = {"title": "Acme renewal", "owner": "alice", "tags": ["secret-project"]}
        client.patch(f"{API}/calls/{call_id}", json=edit)
        assert self.events(client, call_id)[1:] == [
            ("call.update", {"fields": ["title", "tags"]})
        ]

    def test_an_edit_that_changes_nothing_is_not_an_event(self, client):
        call_id = create_call(client, title="Acme")["id"]
        client.patch(f"{API}/calls/{call_id}", json={"title": "Acme"})
        assert len(self.events(client, call_id)) == 1

    def test_a_failed_ingest_is_recorded(self, client):
        """It leaves a call and a stored transcript, so someone put them there."""
        client.post(f"{API}/calls", json={"title": "t", "transcript": "[inaudible]"})
        [call] = client.get(f"{API}/calls").json()["items"]
        assert self.events(client, call["id"]) == [
            ("call.ingest", {"status": "failed", "reason": "empty_transcript"})
        ]

    def test_a_deleted_call_is_still_named(self, client):
        """PostgreSQL used to blank the id in every event of a deleted call."""
        call_id = create_call(client)["id"]
        client.delete(f"{API}/calls/{call_id}")
        actions = [action for action, _ in self.events(client, call_id)]
        assert actions == ["call.ingest", "call.delete"]

    def test_databases_created_by_1_0_are_corrected_at_startup(self, client, settings):
        if "postgresql" not in settings.database_url:
            pytest.skip("SQLite does not enforce foreign keys")

        async def restore_the_old_constraint() -> None:
            async with session_module._engine.begin() as connection:
                await connection.execute(text(
                    "ALTER TABLE audit_events ADD CONSTRAINT "
                    "audit_events_call_id_fkey FOREIGN KEY (call_id) "
                    "REFERENCES calls (id) ON DELETE SET NULL"
                ))

        client.portal.call(restore_the_old_constraint)
        client.portal.call(session_module.create_schema)
        self.test_a_deleted_call_is_still_named(client)


class TestWhileAnAnalysisRuns:
    """Analysis is CPU work. On the event loop, one large transcript stopped
    every other request, the health probe included, until it was done."""

    @pytest.fixture(params=["ingest", "reanalyse"])
    def running(self, request, client):
        """A call whose analysis has started and waits for `release`."""
        started, release = threading.Event(), threading.Event()

        class WaitingAnalyzer:
            name = "waiting"

            def score_text(self, text: str) -> float:
                started.set()
                if not release.wait(10):
                    release.set()  # nobody could reach the server; stop waiting
                return 0.0

        url = f"{API}/calls"
        if request.param == "reanalyse":
            url += f"/{create_call(client)['id']}/reanalyse"
        client.app.state.engine = AnalysisEngine(WaitingAnalyzer())
        with ThreadPoolExecutor(1) as pool:
            request_ = pool.submit(
                client.post, url, json={"title": "t", "transcript": QUALIFIED_CALL}
            )
            assert started.wait(5)
            yield request_, release
            release.set()

    def test_other_requests_are_served(self, client, running):
        analysis, release = running
        assert client.get("/health/live").status_code == 200
        assert len(client.get(f"{API}/calls").json()["items"]) == 1
        assert not release.is_set(), "the server answered only after the analysis"
        release.set()
        assert analysis.result().json()["status"] == "completed"

    def test_an_edit_made_meanwhile_is_kept(self, client, running):
        analysis, release = running
        [call] = client.get(f"{API}/calls").json()["items"]
        client.patch(f"{API}/calls/{call['id']}", json={"title": "renamed"})
        release.set()
        assert analysis.result().json()["title"] == "renamed"

    def test_a_deletion_made_meanwhile_leaves_nothing(self, client, running, blobs):
        analysis, release = running
        [call] = client.get(f"{API}/calls").json()["items"]
        assert client.delete(f"{API}/calls/{call['id']}").status_code == 204
        release.set()
        assert analysis.result().status_code == 404
        assert [path for path in blobs.rglob("*") if path.is_file()] == []
