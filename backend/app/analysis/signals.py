"""Buying-signal and objection detection.

Both work the same way: match reviewed lexicon phrases against the token
stream, keep the evidence, and weight by *who said it*. A prospect saying "we
have budget" is a qualification signal; a rep saying it is a script line. That
attribution is the main thing separating this from keyword counting.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator, Mapping

from app.analysis.lexicons import (
    NEGATION_WINDOW,
    NEGATORS,
    OBJECTION_PHRASES,
    OBJECTION_PLAYBOOK,
    OUTCOME_PHRASES,
    SIGNAL_PHRASES,
)
from app.analysis.text import (
    PhraseMatch,
    PhraseMatcher,
    find_words,
    quote_around,
    tokens_of,
)
from app.domain.models import (
    Evidence,
    Objection,
    ObjectionCategory,
    Signal,
    SignalType,
    SpeakerRole,
    Transcript,
    TranscriptSegment,
)

# How much a match counts for, by who said it. A rep mentioning "pricing" is
# doing their job; a prospect raising it unprompted is information.
_ROLE_WEIGHT: dict[SpeakerRole, float] = {
    SpeakerRole.PROSPECT: 1.0,
    SpeakerRole.UNKNOWN: 0.7,
    SpeakerRole.REP: 0.35,
}

# Objections only count from the buying side; a rep pre-empting an objection
# ("I know the price looks high") is not the prospect objecting.
_OBJECTION_ROLE_WEIGHT: dict[SpeakerRole, float] = {
    SpeakerRole.PROSPECT: 1.0,
    SpeakerRole.UNKNOWN: 0.75,
    SpeakerRole.REP: 0.15,
}

_MAX_EVIDENCE_PER_ITEM = 4

_SIGNAL_MATCHER = PhraseMatcher([
    (phrase, weight, signal_type)
    for signal_type, entries in SIGNAL_PHRASES.items()
    for phrase, weight in entries
])

# A booked meeting is an agreed next step, so a call cannot be "meeting booked" and
# "no next step" at once. "That works" and "let's do that" are left out: on their own
# they may be about anything. Matched apart from the signals above, because "Thursday
# works" is a next step and still mentions a date.
_BOOKING_MATCHER = PhraseMatcher([
    (phrase, weight, SignalType.NEXT_STEP)
    for phrase, weight in OUTCOME_PHRASES["meeting_booked"]
    if weight >= 0.8
])

_OBJECTION_MATCHER = PhraseMatcher([
    (phrase, weight, category)
    for category, entries in OBJECTION_PHRASES.items()
    for phrase, weight in entries
])

_SIGNAL_LABELS: dict[SignalType, str] = {
    SignalType.BUDGET: "Budget discussed",
    SignalType.AUTHORITY: "Decision-making authority indicated",
    SignalType.NEED: "Explicit need or pain described",
    SignalType.TIMELINE: "Timeline referenced",
    SignalType.URGENCY: "Urgency expressed",
    SignalType.COMPETITOR: "Competitor or incumbent mentioned",
    SignalType.ENTHUSIASM: "Strong positive reaction",
    SignalType.NEXT_STEP: "Next step proposed",
    SignalType.TECHNICAL_FIT: "Technical fit explored",
    SignalType.SOCIAL_PROOF: "Proof or references requested",
}


# Punctuation between two words. Hyphens inside a compound do not count.
_PUNCTUATION_RE = re.compile(r"[^\w\s'-]|\s-+\s")

# Where one statement ends and the next begins: the end of a sentence, or a comma
# with the matched phrase starting a clause of its own ("no problem, we have
# budget"). "..." is a hesitation, and other commas are too weak a sign: "it's
# not, you know, my decision" is still a denial.
_STATEMENT_END_RE = re.compile(
    r"(?<!\.)[.!?;:](?=[\"')\u201d]?\s)|,\s+(?:i|we)(?:'[a-z]+)?$"
)

# Subjects of a new clause. After "no" they show it was an answer, even without
# punctuation: "no we have budget". "it" needs a verb too, because of "no IT budget".
_SUBJECTS: frozenset[str] = frozenset({
    "i", "im", "ive", "ill", "id", "we", "were", "weve", "well", "you", "youre",
    "they", "theyre", "he", "she", "its", "that", "thats", "this", "there",
    "theres", "the", "my", "our",
})
_IT_VERBS: frozenset[str] = frozenset({
    "is", "isnt", "was", "wasnt", "does", "doesnt", "costs", "sounds", "looks",
})
_NO_IDIOMS: frozenset[str] = frozenset({"problem", "problems", "worries", "doubt"})

# Objections that a negator turns into their opposite: "not too expensive". The
# rest keep their meaning or are strengthened by one, as in "we don't have the
# bandwidth" or "not until after the summer".
_DENIABLE_OBJECTIONS: frozenset[str] = frozenset({
    "too expensive", "out of our budget", "price is high", "bit pricey",
    "costs too much", "budget is tight", "budget constraints", "hard to justify",
    "too busy", "already have", "security concerns", "startup risk",
    "too complicated", "steep learning curve", "hard to implement", "disruptive",
    "happy with our current", "locked into", "under contract",
})
_OPINION_VERBS: frozenset[str] = frozenset({
    "think", "believe", "feel", "find", "say", "saying",
})


def _negators_before(
    words: list[re.Match[str]],
    tokens: list[str],
    start: int,
    boundary: re.Pattern[str],
) -> Iterator[int]:
    """Positions of the negators whose reach includes the match at ``start``.

    Only tokens strictly before the match are inspected, so objection phrases
    that legitimately contain a negator ("can't afford", "not interested") are
    unaffected. A negator stops at ``boundary``.
    """
    for i in range(max(0, start - NEGATION_WINDOW), start):
        if tokens[i] not in NEGATORS or _is_answer(words, tokens, i):
            continue
        text = words[i].string
        if not boundary.search(text, words[i].end(), words[start].end()):
            yield i


def _is_answer(words: list[re.Match[str]], tokens: list[str], i: int) -> bool:
    """True for a "no" that answers a question instead of negating what follows."""
    if tokens[i] != "no":
        return False
    if tokens[i + 1] in _SUBJECTS or tokens[i + 1] in _NO_IDIOMS:
        return True
    if tokens[i + 1] == "it" and not _IT_VERBS.isdisjoint(tokens[i + 2:i + 3]):
        return True

    def separated(left: int) -> bool:
        text = words[left].string
        return bool(
            _PUNCTUATION_RE.search(text, words[left].end(), words[left + 1].start())
        )

    return separated(i) and (i == 0 or separated(i - 1))


def _is_negated(
    words: list[re.Match[str]], tokens: list[str], match_start: int
) -> bool:
    """True when a negator precedes the match and flips its meaning.

    Without this, "it's not entirely my decision" fires the AUTHORITY phrase
    "my decision" and *adds* qualification points to a call where the prospect
    just told you they cannot buy.
    """
    return bool(list(_negators_before(words, tokens, match_start, _STATEMENT_END_RE)))


def _is_denied(
    words: list[re.Match[str]], tokens: list[str], match: PhraseMatch
) -> bool:
    """True when the prospect says an objection does *not* apply.

    Stricter than ``_is_negated``, because a missed objection is the costlier
    mistake here: any punctuation ends the denial, and so does a new clause
    ("not really it's too expensive") unless an opinion verb introduces it
    ("I don't think it's too expensive").
    """
    if match.phrase not in _DENIABLE_OBJECTIONS:
        return False
    return any(
        tokens[i + 1] in _OPINION_VERBS
        or _SUBJECTS.isdisjoint(tokens[i + 1:match.start])
        for i in _negators_before(words, tokens, match.start, _PUNCTUATION_RE)
    )


def _evidence_for(
    segment: TranscriptSegment, words: list[re.Match[str]], match: PhraseMatch
) -> Evidence:
    return Evidence(
        segment_index=segment.index,
        quote=quote_around(segment.text, words, match),
        speaker=segment.speaker,
        role=segment.role,
        start_s=segment.start_s,
        matched_phrase=match.phrase,
    )


def detect_signals(transcript: Transcript) -> list[Signal]:
    """Extract buying signals, strongest first.

    A signal's strength combines the best single match with a smaller
    contribution from corroborating matches, so three weak mentions of budget
    outrank one, but never outrank an explicit "budget is approved".
    """
    hits: dict[SignalType, list[tuple[float, Evidence]]] = defaultdict(list)

    for seg in transcript.segments:
        role_weight = _ROLE_WEIGHT[seg.role]
        words = find_words(seg.text)
        tokens = tokens_of(words)
        matches = _SIGNAL_MATCHER.find(tokens)
        next_step = {
            position for match in matches if match.key is SignalType.NEXT_STEP
            for position in range(match.start, match.end)
        }
        matches += [
            match for match in _BOOKING_MATCHER.find(tokens)
            if next_step.isdisjoint(range(match.start, match.end))
        ]
        for match in matches:
            if _is_negated(words, tokens, match.start):
                continue
            signal_type: SignalType = match.key  # type: ignore[assignment]
            strength = match.weight * role_weight
            hits[signal_type].append((strength, _evidence_for(seg, words, match)))

    signals: list[Signal] = []
    for signal_type, entries in hits.items():
        entries.sort(key=lambda item: item[0], reverse=True)
        best = entries[0][0]
        corroboration = sum(score for score, _ in entries[1:]) * 0.15
        strength = min(1.0, best + corroboration)
        signals.append(
            Signal(
                type=signal_type,
                label=_SIGNAL_LABELS[signal_type],
                strength=round(strength, 3),
                evidence=[ev for _, ev in entries[:_MAX_EVIDENCE_PER_ITEM]],
            )
        )

    signals.sort(key=lambda s: s.strength, reverse=True)
    return signals


def detect_objections(
    transcript: Transcript, settled: Mapping[str, tuple[int, int]] | None = None
) -> list[Objection]:
    """Extract prospect objections with playbook guidance.

    Also marks whether the rep visibly responded. An unaddressed objection is
    the single most actionable thing a call review can surface, so it is
    tracked explicitly rather than left for the reader to notice.

    ``settled`` maps a speaker to a (segment, token) position; what they raised
    before it is ignored. Filtering here rather than on the result matters: the
    reported evidence is truncated to the strongest matches, so it cannot say
    when an objection was last raised.
    """
    settled = settled or {}
    hits: dict[ObjectionCategory, list[tuple[float, Evidence, int]]] = defaultdict(list)

    for seg in transcript.segments:
        role_weight = _OBJECTION_ROLE_WEIGHT[seg.role]
        words = find_words(seg.text)
        tokens = tokens_of(words)
        settled_at = settled.get(seg.speaker.lower(), (-1, -1))
        for match in _OBJECTION_MATCHER.find(tokens):
            if (seg.index, match.start) < settled_at or _is_denied(
                words, tokens, match
            ):
                continue
            category: ObjectionCategory = match.key  # type: ignore[assignment]
            severity = match.weight * role_weight
            hits[category].append(
                (severity, _evidence_for(seg, words, match), seg.index)
            )

    objections: list[Objection] = []
    for category, entries in hits.items():
        entries.sort(key=lambda item: item[0], reverse=True)
        severity = min(1.0, entries[0][0] + sum(s for s, _, _ in entries[1:]) * 0.1)
        # Below this the "objection" is usually a passing mention, not a blocker.
        if severity < 0.3:
            continue
        last_raised = max(index for _, _, index in entries)
        objections.append(
            Objection(
                category=category,
                label=f"{category.value.replace('_', ' ').title()} objection",
                severity=round(severity, 3),
                evidence=[ev for _, ev, _ in entries[:_MAX_EVIDENCE_PER_ITEM]],
                suggested_response=OBJECTION_PLAYBOOK[category],
                addressed=_was_addressed(transcript, last_raised),
            )
        )

    objections.sort(key=lambda o: o.severity, reverse=True)
    return objections


def _was_addressed(transcript: Transcript, raised_at: int, window: int = 4) -> bool:
    """True when the rep gave a substantive reply within the next few turns.

    "Substantive" is a length threshold rather than a content check: a one-word
    acknowledgement does not handle an objection, and anything longer is at
    least an attempt. This is intentionally a low bar -- the field flags
    *silence*, and the reviewer judges quality.
    """
    for seg in transcript.segments[raised_at + 1: raised_at + 1 + window]:
        if seg.role is SpeakerRole.REP and seg.word_count >= 15:
            return True
    return False
