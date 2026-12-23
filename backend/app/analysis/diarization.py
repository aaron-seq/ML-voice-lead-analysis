"""Speaker role inference.

Transcripts arrive with labels like ``spk_0`` that say nothing about who is
selling. Almost every downstream metric depends on knowing which side is which:
"the prospect asked about pricing" and "the rep asked about pricing" mean
opposite things.

This assigns roles per *speaker* (not per segment) using discourse markers and
question/answer asymmetry. When the evidence is weak it returns ``UNKNOWN``
rather than guessing -- the scorer then falls back to speaker-agnostic
behaviour instead of confidently mis-attributing every signal.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from app.analysis.lexicons import PROSPECT_MARKERS, REP_MARKERS
from app.analysis.text import PhraseMatcher, is_question, tokenize
from app.domain.models import SpeakerRole, Transcript

# Below this margin between the two sides' scores, the call is left unlabelled.
_DECISION_MARGIN = 0.15

# The most talk that may belong to speakers with no known side before a call
# stops being treated as two-party. Leaving out a share u moves the rep's talk
# ratio r by at most u * max(r, 1 - r), so at 10% a normally balanced call is
# off by five to six points. That is the gap published samples put between won
# and lost calls (57% against 62%), so any more and the ratio says nothing. It
# still absorbs a wrong-room interjection or a colleague saying goodbye.
MAX_UNATTRIBUTED_SHARE = 0.10

_REP_MATCHER = PhraseMatcher([(p, 1.0, "rep") for p in REP_MARKERS])
_PROSPECT_MATCHER = PhraseMatcher([(p, 1.0, "prospect") for p in PROSPECT_MARKERS])

# Explicit labels some tools emit. Checked before any heuristic, as whole words:
# "lead" is not in "Leadbetter" and "rep" is not in "Prep Cook".
#
# These words state a side on their own, whatever title surrounds them:
# "Prospect - Head of Sales" is a buyer, "Customer Service Rep" a seller.
_DECISIVE: dict[str, SpeakerRole] = {
    "rep": SpeakerRole.REP, "representative": SpeakerRole.REP,
    "agent": SpeakerRole.REP, "seller": SpeakerRole.REP,
    "salesperson": SpeakerRole.REP, "salesrep": SpeakerRole.REP,
    "salesman": SpeakerRole.REP, "saleswoman": SpeakerRole.REP,
    "prospect": SpeakerRole.PROSPECT, "buyer": SpeakerRole.PROSPECT,
}
# These also turn up in the other side's job titles, so they count only when no
# decisive word is present and they do not contradict each other.
_SUGGESTIVE: dict[str, SpeakerRole] = {
    "sales": SpeakerRole.REP,
    "customer": SpeakerRole.PROSPECT, "client": SpeakerRole.PROSPECT,
}
# After "customer" or "client", these name a team at the seller.
_SELLER_TEAMS = frozenset({"success", "support", "service", "services"})

_LABEL_WORD_RE = re.compile(r"[^\W\d_]+")


def _role_from_label(speaker: str) -> SpeakerRole | None:
    """The side a speaker label states, or None when it does not state one.

    Digits and separators are ignored, so "rep_1", "Prospect 2" and "AGENT-01"
    all work. A label naming both sides ("Buyer's Agent") names neither.
    """
    words = _LABEL_WORD_RE.findall(speaker.lower())
    if words == ["lead"]:
        # Only on its own. Inside a title it means "head of", and either side
        # can have an Engineering Lead.
        return SpeakerRole.PROSPECT
    side = _only_side(words, _DECISIVE)
    if side is None and any(
        first in ("customer", "client") and second in _SELLER_TEAMS
        for first, second in pairwise(words)
    ):
        return SpeakerRole.REP
    return side or _only_side(words, _SUGGESTIVE)


def _only_side(
    words: list[str], table: dict[str, SpeakerRole]
) -> SpeakerRole | None:
    """The one side ``words`` name in ``table``; None for neither or both."""
    sides = {
        role
        for word in words
        if (role := table.get(word) or table.get(word.removesuffix("s")))
    }
    return sides.pop() if len(sides) == 1 else None


@dataclass
class _SpeakerStats:
    words: int = 0
    segments: int = 0
    questions: int = 0
    rep_markers: int = 0
    prospect_markers: int = 0
    first_index: int = field(default=10**9)


def infer_roles(transcript: Transcript) -> Transcript:
    """Return a transcript with ``role`` populated on every segment.

    A role the source declared is kept, and settles that speaker's other turns.
    The input is not mutated; segments are rebuilt with roles attached.
    """
    stats: dict[str, _SpeakerStats] = defaultdict(_SpeakerStats)
    declared: dict[str, SpeakerRole] = {}

    for seg in transcript.segments:
        key = seg.speaker.lower()
        if seg.role is not SpeakerRole.UNKNOWN:
            declared.setdefault(key, seg.role)
        entry = stats[key]
        entry.words += seg.word_count
        entry.segments += 1
        entry.first_index = min(entry.first_index, seg.index)
        if is_question(seg.text):
            entry.questions += 1
        tokens = tokenize(seg.text)
        entry.rep_markers += len(_REP_MATCHER.find(tokens))
        entry.prospect_markers += len(_PROSPECT_MATCHER.find(tokens))

    roles = _assign(stats, declared)
    return transcript.model_copy(
        update={
            "segments": [
                seg if seg.role is not SpeakerRole.UNKNOWN
                else seg.model_copy(update={"role": roles[seg.speaker.lower()]})
                for seg in transcript.segments
            ]
        }
    )


def _assign(
    stats: dict[str, _SpeakerStats], declared: dict[str, SpeakerRole]
) -> dict[str, SpeakerRole]:
    total_words = sum(s.words for s in stats.values())

    def negligible(speakers: list[str]) -> bool:
        words = sum(stats[s].words for s in speakers)
        return words <= MAX_UNATTRIBUTED_SHARE * total_words

    # An explicit label anywhere in the transcript is authoritative.
    explicit = {
        speaker: role
        for speaker in stats
        if (role := declared.get(speaker) or _role_from_label(speaker)) is not None
    }
    resolved = dict.fromkeys(stats, SpeakerRole.UNKNOWN) | explicit
    unnamed = sorted(
        (s for s in stats if s not in explicit),
        key=lambda s: stats[s].words,
        reverse=True,
    )
    if explicit:
        # With one side named, the only other substantial speaker is the other.
        sides = set(explicit.values())
        if len(sides) == 1 and unnamed and negligible(unnamed[1:]):
            resolved[unnamed[0]] = (
                SpeakerRole.PROSPECT if SpeakerRole.REP in sides
                else SpeakerRole.REP
            )
        return resolved

    # A single speaker (undiarised transcript) cannot be split by role.
    if len(stats) < 2:
        return resolved

    # The comparison below only means something between two speakers. With a
    # third doing real talking, the top two may well be on the same side.
    if not negligible(unnamed[2:]):
        return resolved

    a_name, b_name = unnamed[:2]
    a, b = stats[a_name], stats[b_name]
    score_a = _rep_likelihood(a, b)
    score_b = _rep_likelihood(b, a)

    if abs(score_a - score_b) < _DECISION_MARGIN:
        return resolved

    if score_a > score_b:
        resolved[a_name], resolved[b_name] = SpeakerRole.REP, SpeakerRole.PROSPECT
    else:
        resolved[a_name], resolved[b_name] = SpeakerRole.PROSPECT, SpeakerRole.REP
    return resolved


def _rep_likelihood(subject: _SpeakerStats, other: _SpeakerStats) -> float:
    """Weighted evidence that ``subject`` is the sales rep, on [0, 1].

    Three independent cues, in descending reliability:
      * discourse markers ("reaching out", "let me walk you through")
      * question rate -- reps run discovery, so they ask proportionally more
      * who spoke first -- on a cold call, the rep opens
    """
    marker_total = subject.rep_markers + subject.prospect_markers
    marker_score = (
        subject.rep_markers / marker_total if marker_total else 0.5
    )

    subject_rate = subject.questions / max(1, subject.segments)
    other_rate = other.questions / max(1, other.segments)
    rate_total = subject_rate + other_rate
    question_score = subject_rate / rate_total if rate_total else 0.5

    opener_score = 1.0 if subject.first_index < other.first_index else 0.0

    return 0.55 * marker_score + 0.30 * question_score + 0.15 * opener_score
