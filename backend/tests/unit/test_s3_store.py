"""The S3 store, driven through botocore's own request validation.

``Stubber`` rejects a call whose parameters do not fit the S3 service model or
the expectation given here, and replies with the error codes S3 documents.
"""

from __future__ import annotations

import io
import logging
import sys

import pytest

from app.core.config import StorageBackend
from app.core.errors import NotFoundError, StorageError
from app.storage.s3 import S3BlobStore

KEY = "transcripts/abc"
OBJECT = {"Bucket": "calls", "Key": f"callsense/{KEY}"}
# Shaped like a real denial: it names the account, the role and the bucket.
AWS_DETAIL = "User: arn:aws:sts::123456789012:assumed-role/api is not authorized"


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    return S3BlobStore(bucket="calls", prefix="callsense/")


@pytest.fixture
def s3(store):
    from botocore.stub import Stubber

    with Stubber(store._client) as stubber:
        yield stubber
        stubber.assert_no_pending_responses()


async def test_put_encrypts_and_returns_a_uri(store, s3):
    s3.add_response("put_object", {}, {
        **OBJECT, "Body": b"hello", "ContentType": "text/plain",
        "ServerSideEncryption": "AES256",
    })
    assert await store.put(KEY, b"hello") == f"s3://calls/callsense/{KEY}"


async def test_get_returns_the_stored_bytes(store, s3):
    from botocore.response import StreamingBody

    body = StreamingBody(io.BytesIO(b"hello"), content_length=5)
    s3.add_response("get_object", {"Body": body}, OBJECT)
    assert await store.get(KEY) == b"hello"


async def test_missing_key_raises_not_found(store, s3):
    s3.add_client_error("get_object", "NoSuchKey", http_status_code=404)
    with pytest.raises(NotFoundError):
        await store.get(KEY)


async def test_delete(store, s3):
    s3.add_response("delete_object", {}, OBJECT)
    await store.delete(KEY)


async def test_exists(store, s3):
    s3.add_response("head_object", {}, OBJECT)
    s3.add_client_error("head_object", "404", http_status_code=404)
    assert await store.exists(KEY)
    assert not await store.exists(KEY)


async def test_health_reports_a_reachable_bucket(store, s3):
    s3.add_response("head_bucket", {}, {"Bucket": "calls"})
    assert await store.health() == (True, "s3://calls")


@pytest.mark.parametrize(("operation", "call"), [
    ("put_object", lambda store: store.put(KEY, b"x")),
    ("get_object", lambda store: store.get(KEY)),
    ("delete_object", lambda store: store.delete(KEY)),
    ("head_object", lambda store: store.exists(KEY)),
])
async def test_aws_error_text_is_logged_but_not_returned(
    store, s3, caplog, operation, call
):
    s3.add_client_error(operation, "AccessDenied", AWS_DETAIL, 403)
    with caplog.at_level(logging.ERROR), pytest.raises(StorageError) as exc:
        await call(store)
    assert "arn:aws" not in str(exc.value.to_dict())
    assert AWS_DETAIL in caplog.text


async def test_unhealthy_detail_does_not_carry_aws_error_text(store, s3, caplog):
    s3.add_client_error("head_bucket", "403", AWS_DETAIL, 403)
    with caplog.at_level(logging.ERROR):
        ok, detail = await store.health()
    assert not ok
    assert "arn:aws" not in detail
    assert AWS_DETAIL in caplog.text


def test_missing_boto3_stops_startup_with_the_fix(settings, monkeypatch):
    """It used to start, then answer the first upload with a 502."""
    from fastapi.testclient import TestClient

    from app.main import create_app

    monkeypatch.setitem(sys.modules, "boto3", None)
    app = create_app(settings.model_copy(
        update={"storage_backend": StorageBackend.S3, "s3_bucket": "calls"}
    ))
    with (
        pytest.raises(StorageError, match=r"requirements-s3\.txt"),
        TestClient(app),
    ):
        pass
