"""Call ingestion: store the transcript, analyse it, persist the result.

This is the single write path into the product. Keeping it in one place means
the HTTP upload endpoint, the JSON endpoint and the CLI importer cannot drift
apart in how they name, store or analyse a call.
"""

from __future__ import annotations

import logging
import math
import re
import uuid

from anyio import CapacityLimiter, to_thread

from app.analysis.engine import AnalysisEngine
from app.core.errors import CallSenseError, UnsupportedFormatError
from app.core.metrics import record_ingestion_failure
from app.db.repository import AuditRepository, CallRepository
from app.domain.models import AnalysisStatus, Call, CallAnalysis, Transcript
from app.storage.base import BlobStore

logger = logging.getLogger(__name__)

_TITLE_CLEAN = re.compile(r"[^\w\s.'-]+")

# Two, so that a large transcript does not hold up a small one. More would not be
# faster, because analyses share one core (the GIL), and each large one can need
# hundreds of megabytes. Separate from the default limiter, so that analyses never
# use up the threads that FastAPI needs.
_ANALYSIS_THREADS = CapacityLimiter(2)


def new_call_id() -> str:
    """Opaque, unguessable id.

    Not derived from the filename: filenames leak customer names into URLs and
    collide across uploads.
    """
    return uuid.uuid4().hex[:16]


def derive_title(filename: str | None, fallback: str = "Untitled call") -> str:
    if not filename:
        return fallback
    stem = filename.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    cleaned = _TITLE_CLEAN.sub(" ", stem).strip()
    cleaned = re.sub(r"[_-]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned[:200] or fallback


async def analyse_transcript(
    engine: AnalysisEngine,
    content: bytes | str,
    call_id: str,
    filename: str | None = None,
) -> tuple[Transcript, CallAnalysis]:
    """Run the engine, refusing a result that could not be stored.

    In a thread, because a large transcript takes seconds and the event loop
    has to go on serving other requests, health checks included.
    """
    transcript, analysis = await to_thread.run_sync(
        engine.analyse_text, content, call_id, filename, limiter=_ANALYSIS_THREADS
    )
    # Python's JSON parser accepts Infinity; PostgreSQL's does not.
    if any(math.isinf(s.start_s or 0) or math.isinf(s.end_s or 0)
           for s in transcript.segments):
        raise UnsupportedFormatError("Transcript timings must be finite numbers")
    return transcript, analysis


class IngestionService:
    """Coordinates blob storage, the analysis engine and the database."""

    def __init__(
        self,
        repository: CallRepository,
        blob_store: BlobStore,
        engine: AnalysisEngine,
        audit: AuditRepository | None = None,
    ) -> None:
        self._repo = repository
        self._blobs = blob_store
        self._engine = engine
        self._audit = audit

    async def ingest(
        self,
        content: bytes | str,
        title: str,
        principal_id: str,
        filename: str | None = None,
        owner: str | None = None,
        tags: list[str] | None = None,
    ) -> Call:
        """Store and analyse a transcript.

        The raw transcript is persisted *before* analysis so that a parsing or
        engine failure still leaves the source recoverable and re-analysable
        instead of discarding the customer's upload.
        """
        call_id = new_call_id()
        raw = content.encode("utf-8") if isinstance(content, str) else content

        blob_key = f"transcripts/{call_id}"
        source_uri = await self._blobs.put(blob_key, raw, "text/plain; charset=utf-8")

        try:
            await self._repo.create(
                call_id=call_id,
                title=title,
                source_format="unknown",
                source_uri=source_uri,
                owner=owner,
                tags=tags,
            )
            # Also ends the transaction: SQLite allows one writer at a time, so
            # keeping it open during the analysis would block every other write.
            await self._repo.commit()
        except BaseException:
            # Without a row nobody could find this transcript, or delete it.
            await self._delete_blobs(call_id)
            raise

        try:
            transcript, analysis = await analyse_transcript(
                self._engine, raw, call_id, filename
            )
            call = await self._repo.attach_analysis(
                call_id, analysis, transcript.word_count, transcript.source_format
            )
            # Persist the normalised transcript so the UI can show role-attributed
            # turns without re-parsing, and so evidence indices stay valid.
            await self._blobs.put(
                f"parsed/{call_id}",
                transcript.model_dump_json().encode("utf-8"),
                "application/json",
            )

            if self._audit:
                await self._audit.record(
                    principal_id,
                    "call.ingest",
                    call_id,
                    {"title": title, "format": transcript.source_format,
                     "words": transcript.word_count},
                )
            await self._repo.commit()
        except Exception as exc:
            # A bad transcript is the user's problem to fix, but the record and
            # the stored blob remain so they can see what was rejected and why.
            record_ingestion_failure(
                exc.code if isinstance(exc, CallSenseError) else "unexpected_error"
            )
            await self._record_failure(call_id, principal_id, "call.ingest", exc)
            raise

        logger.info(
            "Call ingested",
            extra={
                "call_id": call_id,
                "format": transcript.source_format,
                "lead_score": analysis.lead_score.score,
            },
        )
        return call

    async def reanalyse(self, call_id: str, principal_id: str) -> Call:
        """Re-run the current engine over a stored transcript.

        The reason ``ENGINE_VERSION`` is persisted: after a scoring change,
        this brings an old call up to date without needing the original upload.
        """
        call = await self._repo.get(call_id)
        # Give the connection back: storage and analysis can take seconds.
        await self._repo.commit()
        raw = await self._blobs.get(f"transcripts/{call_id}")

        try:
            transcript, analysis = await analyse_transcript(self._engine, raw, call_id)
        except Exception as exc:
            await self._record_failure(call_id, principal_id, "call.reanalyse", exc)
            raise

        updated = await self._repo.attach_analysis(
            call_id, analysis, transcript.word_count, transcript.source_format
        )
        await self._blobs.put(
            f"parsed/{call_id}",
            transcript.model_dump_json().encode("utf-8"),
            "application/json",
        )

        if self._audit:
            await self._audit.record(
                principal_id,
                "call.reanalyse",
                call_id,
                {"engine_version": analysis.metadata.engine_version,
                 "previous_score": call.lead_score,
                 "new_score": analysis.lead_score.score},
            )
        await self._repo.commit()
        return updated

    async def update(
        self,
        call_id: str,
        principal_id: str,
        title: str | None = None,
        owner: str | None = None,
        tags: list[str] | None = None,
    ) -> Call:
        """Edit a call's metadata. The audit names the changed fields, not their
        values, which can identify a customer."""
        before = await self._repo.get(call_id)
        updated = await self._repo.update_metadata(call_id, title, owner, tags)
        changed = [
            field for field in ("title", "owner", "tags")
            if getattr(before, field) != getattr(updated, field)
        ]
        if self._audit and changed:
            await self._audit.record(
                principal_id, "call.update", call_id, {"fields": changed}
            )
        await self._repo.commit()
        return updated

    async def delete(self, call_id: str, principal_id: str) -> None:
        """Remove a call and its stored blobs.

        Audited, because deleting recorded customer conversations is exactly
        what a compliance review will ask about.
        """
        await self._repo.get(call_id)  # 404 before any destructive work

        if self._audit:
            await self._audit.record(principal_id, "call.delete", call_id, {})

        await self._repo.delete(call_id)
        # The transcript cannot be recovered, so it goes only once the row's
        # deletion is certain.
        await self._repo.commit()
        await self._delete_blobs(call_id)

    async def _record_failure(
        self, call_id: str, principal_id: str, action: str, exc: Exception
    ) -> None:
        """Mark a call as failed, and commit: re-raising rolls the session back.

        The message is stored and shown to every viewer, so only errors that
        were worded for the caller are repeated; the rest go to the log.
        """
        if isinstance(exc, CallSenseError) and exc.status_code < 500:
            message = exc.message
            logger.warning(
                "Analysis failed", extra={"call_id": call_id, "reason": exc.code}
            )
        else:
            message = (
                "Analysis failed because of an internal error. The transcript is "
                "kept, so the call can be re-analysed."
            )
            logger.error(
                "Unexpected analysis failure", exc_info=exc, extra={"call_id": call_id}
            )
        await self._repo.rollback()  # whatever was half written when it failed
        await self._repo.mark_status(call_id, AnalysisStatus.FAILED, message)
        if self._audit:
            await self._audit.record(
                principal_id, action, call_id,
                {"status": "failed", "reason": getattr(exc, "code", "unexpected_error")},
            )
        await self._repo.commit()

    async def _delete_blobs(self, call_id: str) -> None:
        for key in (f"transcripts/{call_id}", f"parsed/{call_id}"):
            try:
                await self._blobs.delete(key)
            except Exception:
                # There is no row; an orphaned blob is a cleanup task, not a
                # reason to fail the user's delete.
                logger.warning("Failed to delete blob", extra={"key": key})
