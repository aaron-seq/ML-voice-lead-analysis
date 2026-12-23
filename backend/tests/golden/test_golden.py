"""Golden-transcript regression suite (issue #45).

The rest of the suite asserts *properties*: a rejection outranks a positive
phrase, weights sum to 100. Properties survive a weight change that quietly
moves every call in a corpus by eight points. This file asserts *values*: the
band, outcome and score each pinned transcript produces today, so that a change
to the engine's judgement shows up as a diff a reviewer reads rather than as a
number someone notices is wrong a month later.

It does not claim the pinned scores are *correct* -- that needs labelled
outcomes (#42). It claims they do not change without someone meaning it to.

Updating
--------
When a change is supposed to move scores::

    pytest tests/golden --update-golden

That rewrites ``expected.json``, and it refuses to record moved scores unless
``ENGINE_VERSION`` was bumped in the same change. CI checks the same thing against
the base branch of a pull request, so editing the file by hand does not avoid it. Stored analyses carry the
engine version that produced them, so a scoring change that keeps the old
version number makes old and new results indistinguishable. The refusal turns
that bump from something remembered into something enforced.

Adding a case needs no bump: drop a transcript into ``cases/`` (or
``examples/transcripts/``) and run the update.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from app.analysis.engine import AnalysisEngine
from app.domain.models import ENGINE_VERSION

GOLDEN_DIR = Path(__file__).resolve().parent
REPO_ROOT = GOLDEN_DIR.parents[2]
EXPECTED = GOLDEN_DIR / "expected.json"

# Every shipped example is pinned, plus targeted cases for behaviour that is
# easy to break without noticing. Examples are referenced in place rather than
# copied, so editing one fails this suite until the change is deliberate.
SOURCES = (REPO_ROOT / "examples" / "transcripts", GOLDEN_DIR / "cases")
SUFFIXES = {".txt", ".vtt", ".srt", ".json"}

# The engine is deterministic and rounds scores to one decimal place, so this
# is not slack for "close enough": it absorbs a last-digit rounding flip across
# platforms and nothing more. A real scoring change moves a score by far more.
SCORE_TOLERANCE = 0.1


def _case_paths() -> list[Path]:
    return sorted(
        path
        for source in SOURCES
        for path in source.iterdir()
        if path.is_file() and path.suffix in SUFFIXES
    )


def _key(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _analyse(path: Path) -> dict[str, object]:
    _, analysis = AnalysisEngine().analyse_text(
        path.read_bytes(), call_id=path.stem, filename=path.name
    )
    return {
        "band": analysis.lead_score.band.value,
        "outcome": analysis.outcome.label.value,
        "score": analysis.lead_score.score,
    }


def _differs(old: dict, new: dict) -> bool:
    return (
        old["band"] != new["band"]
        or old["outcome"] != new["outcome"]
        # Rounded, because 73.8 - 73.7 is slightly more than 0.1 in floating point.
        or round(abs(float(old["score"]) - float(new["score"])), 1) > SCORE_TOLERANCE
    )


def _regenerate() -> None:
    fresh = {_key(path): _analyse(path) for path in _case_paths()}

    if EXPECTED.exists():
        recorded = json.loads(EXPECTED.read_text(encoding="utf-8"))
        moved = sorted(
            key
            for key, result in fresh.items()
            if key in recorded["cases"] and _differs(recorded["cases"][key], result)
        )
        if moved and recorded["engine_version"] == ENGINE_VERSION:
            pytest.fail(
                f"Scores moved for {len(moved)} pinned transcript(s) but "
                f"ENGINE_VERSION is still {ENGINE_VERSION}:\n  "
                + "\n  ".join(moved)
                + "\nBump ENGINE_VERSION in app/domain/models.py so stored "
                "analyses from the old engine stay distinguishable, then rerun "
                "with --update-golden.",
                pytrace=False,
            )

    EXPECTED.write_text(
        json.dumps(
            {"engine_version": ENGINE_VERSION, "cases": fresh},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def expected(request: pytest.FixtureRequest) -> dict:
    if request.config.getoption("--update-golden"):
        _regenerate()
    if not EXPECTED.exists():
        pytest.fail("expected.json is missing; run with --update-golden", pytrace=False)
    return json.loads(EXPECTED.read_text(encoding="utf-8"))


def test_every_transcript_on_disk_is_pinned(expected: dict) -> None:
    """A case added or deleted without updating the fixtures is a silent gap."""
    on_disk = {_key(path) for path in _case_paths()}
    pinned = set(expected["cases"])
    assert on_disk == pinned, (
        f"Unpinned: {sorted(on_disk - pinned)}; "
        f"stale: {sorted(pinned - on_disk)}. Run pytest tests/golden --update-golden."
    )


def test_fixtures_were_recorded_by_this_engine_version(expected: dict) -> None:
    """ENGINE_VERSION moved without regenerating, so the fixtures are vouching
    for an engine that no longer exists."""
    assert expected["engine_version"] == ENGINE_VERSION, (
        f"Fixtures were recorded by engine {expected['engine_version']}, this is "
        f"{ENGINE_VERSION}. Run pytest tests/golden --update-golden."
    )


@pytest.mark.parametrize("path", _case_paths(), ids=_key)
def test_pinned_result_is_unchanged(path: Path, expected: dict) -> None:
    pinned = expected["cases"].get(_key(path))
    if pinned is None:
        pytest.fail(f"{_key(path)} is not pinned; run --update-golden", pytrace=False)

    actual = _analyse(path)
    assert not _differs(pinned, actual), (
        f"{_key(path)} changed: pinned {pinned}, now {actual}. If this change is "
        "intended, bump ENGINE_VERSION and run pytest tests/golden --update-golden "
        "so the movement appears in the diff."
    )


def _at_base(ref: str, path: Path) -> bytes | None:
    """A file as it was at ``ref``, or None if it did not exist there."""
    shown = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{ref}:{_key(path)}"],
        capture_output=True,
        check=False,
    )
    return shown.stdout if shown.returncode == 0 else None


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


@pytest.mark.skipif(not os.environ.get("GOLDEN_BASE"), reason="GOLDEN_BASE is not set")
def test_moved_scores_came_with_a_newer_engine_version(expected: dict) -> None:
    """Compare with the base branch, not with a file this change can edit.

    CI sets ``GOLDEN_BASE``. To run it locally: ``GOLDEN_BASE=main pytest
    tests/golden``.
    """
    ref = os.environ["GOLDEN_BASE"]
    subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        check=True,
        capture_output=True,
    )
    recorded = _at_base(ref, EXPECTED)
    if recorded is None:
        pytest.skip(f"no pinned scores at {ref}")
    base = json.loads(recorded)

    moved = [
        key
        for key, old in base["cases"].items()
        # An edited transcript is a different call, so its score may move.
        if key in expected["cases"]
        and _at_base(ref, REPO_ROOT / key) == (REPO_ROOT / key).read_bytes()
        and _differs(old, expected["cases"][key])
    ]
    assert not moved or _version(ENGINE_VERSION) > _version(base["engine_version"]), (
        f"Scores moved since {ref} for {moved}, but ENGINE_VERSION is "
        f"{ENGINE_VERSION} and was {base['engine_version']}. It has to go up."
    )
