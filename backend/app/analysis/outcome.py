"""Call outcome classification, summarisation and next-best-action.

These three are grouped because they all answer "so what?" rather than "what
was said": they turn the raw analysis into something a rep can act on before
their next call.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import groupby, pairwise
from typing import NamedTuple

from app.analysis.lexicons import (
    LISTENER_TOKENS,
    NEGATORS,
    OPT_OUT_PHRASES,
    OUTCOME_PHRASES,
    RELAY_CUES,
    SLOT_AGREEMENT_PHRASES,
    SLOT_LEAD_INS,
    STOPWORDS,
    VENDOR_NOUNS,
)
from app.analysis.text import (
    PhraseMatch,
    PhraseMatcher,
    is_question,
    tokenize,
    truncate_quote,
)
from app.domain.models import (
    ActionPriority,
    CallOutcome,
    CallOutcomeLabel,
    CallSummary,
    Evidence,
    LeadBand,
    LeadScore,
    NextAction,
    Objection,
    ObjectionCategory,
    RiskFlag,
    Signal,
    SignalType,
    SpeakerRole,
    TalkMetrics,
    Transcript,
    TranscriptSegment,
)

_OUTCOME_MATCHER = PhraseMatcher([
    (phrase, weight, label)
    for label, entries in OUTCOME_PHRASES.items()
    for phrase, weight in entries
])

_OPT_OUT_MATCHER = PhraseMatcher([(phrase, 1.0, None) for phrase in OPT_OUT_PHRASES])

# Rejections are decisive regardless of anything else agreed on the call, so
# they outrank the positive outcomes when both fire.
_OUTCOME_PRECEDENCE: dict[str, int] = {
    "not_interested": 5,
    "not_a_fit": 5,
    "gatekeeper_only": 4,
    "meeting_booked": 3,
    "follow_up_agreed": 2,
    "information_requested": 1,
}

# The closing portion of a call is where outcomes are actually agreed; matches
# there are weighted more heavily than the same phrase mid-discovery.
_CLOSING_FRACTION = 0.35
_CLOSING_BOOST = 1.35

REJECTION_OUTCOMES = frozenset({
    CallOutcomeLabel.NOT_INTERESTED,
    CallOutcomeLabel.NOT_A_FIT,
})

# "Not a fit" and "doesn't fit" are transitive: they need an object, and when
# the object is elided ("it doesn't fit", "we're not a fit") that object is the
# offering, which is a rejection. When an explicit object follows naming a date
# or a schedule, the speaker is rejecting a *timeline*, and that is frequently
# the opposite of a rejection.
#
# Found by a real transcript: "The other vendor wanted six weeks for a POC,
# which doesn't fit February at all" classified the call as NOT_A_FIT, and
# because a rejection hard-overrides the band, a call with approved budget, a
# named deadline and a booked next step came out DISQUALIFIED. The prospect was
# saying a competitor was too slow.
_SCHEDULE_OBJECTS: frozenset[str] = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "q1", "q2", "q3", "q4",
    "monday", "tuesday", "wednesday", "thursday", "friday",
    "timeline", "timelines", "timescale", "timescales", "schedule", "schedules",
    "deadline", "deadlines", "date", "dates", "window", "timeframe",
    "quarter", "month", "week", "sprint",
})

# How far past the match to look for that object. Enough for "doesn't fit our
# timeline" and "doesn't fit the February deadline", not enough to reach into
# the next clause.
_OBJECT_LOOKAHEAD = 3


# Where one statement ends and the next begins: punctuation, or a connective
# that starts a new thought. Zero-width, so each clause keeps its punctuation.
_CLAUSE_BREAK = re.compile(
    r"(?<=[.!?,;:\u2026\u2014\u2013])|(?<=\s-\s)"
    r"|(?=\b(?:which|so|because|but|that's why)\b)",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])")


class _Clause(NamedTuple):
    """The clause a phrase was matched in, as tokens around the match."""

    before: list[str]
    after: list[str]
    following: list[str]
    is_question: bool


def _clause_of(
    text: str, match: PhraseMatch, breaks: re.Pattern[str] = _CLAUSE_BREAK
) -> _Clause:
    parts = breaks.split(text)
    clauses = [tokenize(part) for part in parts]
    start = 0
    for i, tokens in enumerate(clauses):
        if match.start < start + len(tokens):
            return _Clause(
                before=tokens[:match.start - start],
                after=tokens[match.end - start:],
                following=next(filter(None, clauses[i + 1:]), []),
                is_question=parts[i].endswith("?"),
            )
        start += len(tokens)
    raise ValueError(f"{match.phrase!r} was not matched in this text")


def _rejection_targets_a_schedule(text: str, match: PhraseMatch) -> bool:
    """Whether a rejection phrase is aimed at a date rather than the offering."""
    # "Stop calling me every week" is an opt-out whatever follows it. "Don't call"
    # is the exception: "don't call on Monday" does only rule out a day.
    if match.phrase != "don't call" and any(
        phrase in match.phrase for phrase in OPT_OUT_PHRASES
    ):
        return False
    # Within the clause: in "we're not interested. Don't schedule a demo" the
    # schedule belongs to the next statement.
    after = _clause_of(text, match).after
    return not _SCHEDULE_OBJECTS.isdisjoint(after[:_OBJECT_LOOKAHEAD])


# Issue #40: "the other vendor said we're not a fit" and "we told the incumbent
# we're not interested in renewing" are the prospect describing a competitor,
# and are if anything buying signals. Swallowing a genuine rejection is worse
# than letting a false one through, so only these two shapes are recognised,
# and the words must be adjacent: "our current vendor is fine, we're not
# interested" and "our vendor management team said ..." are real rejections.
_VENDOR = rf"(?:{'|'.join(VENDOR_NOUNS)})"
_HEDGE = r"(?: (?:just|really|probably|simply))?"

# A vendor turned the prospect down. Only "we": "our IT provider said it's not
# a fit" is advice about the caller's product.
_VENDOR_SAID_WE_ARE = re.compile(
    rf"\b{_VENDOR}s?(?: (?:has|have|had|just|already|also|actually))*"
    r" (?:said|says|told|tells|decided|felt|thought|thinks)(?: us| me)?(?: that)?"
    rf" (?:were|we are|we were|im|i am|i was){_HEDGE}$"
)
# "Not a fit for them" is that vendor's verdict; "not a fit for this kind of
# tool" is a reason not to buy ours either.
_FOR_SOMETHING_ELSE = re.compile(r"^for (?!(?:\w+ ){0,2}(?:them|they|their|theirs)\b)")

# The prospect turned a vendor down. The object must belong to that vendor:
# "we told the incumbent we're not interested in switching" is a rejection of
# us, and so may be one with no object at all. A bare "the vendor" can be us too,
# when one prospect says it to another.
_TOLD_VENDOR = re.compile(
    r"\b(?:told|tell|informed|notified) (?!the (?:vendor|supplier|provider)\b)"
    rf"(?:the|our|that) (?:\w+ ){{0,2}}{_VENDOR}"
    rf"(?: that)? (?:were|we are|im|i am|theyre|they are){_HEDGE}$"
)
_VENDORS_OWN = re.compile(
    r"^(?:for (?:us|them)"
    r"|in (?:an? )?(?:renew\w*|extending|extension|staying|continuing|their|them"
    r"|(?:working|going|moving forward) with them))\b"
)

# "... in their tool or anyone else's" includes the caller without naming them.
_ANYONE = frozenset({"anyone", "anybody", "anything", "else", "elses"})


def _is_between_prospect_and_vendor(text: str, match: PhraseMatch) -> bool:
    """Whether a rejection was exchanged with another vendor, not the caller."""
    clause = _clause_of(text, match)
    said = {*clause.before, *clause.after}
    # "... in renewing, and the same goes for you" extends it to the caller.
    if (
        {"and", "or", "nor", "neither"} & set(clause.following[:1])
        or {"same", "goes"} & set(clause.following)
    ):
        said.update(clause.following)
    # "Like I told the other vendor, ..." repeats it to the caller.
    if said & (LISTENER_TOKENS | _ANYONE) or {"like", "as"} & set(clause.before):
        return False

    before, after = " ".join(clause.before), " ".join(clause.after)
    if _VENDOR_SAID_WE_ARE.search(before):
        # A vendor saying "we're not interested" is speaking for the prospect.
        return (
            match.key == CallOutcomeLabel.NOT_A_FIT.value
            and not _FOR_SOMETHING_ELSE.match(after)
        )
    return bool(_TOLD_VENDOR.search(before) and _VENDORS_OWN.match(after))


# Where something was said: (segment index, token offset), so that two phrases
# within one utterance are still ordered correctly.
Position = tuple[int, int]


def slot_agreements(transcript: Transcript) -> dict[str, Position]:
    """Where each prospect last agreed to a named day, keyed by speaker.

    A prospect who says no and then agrees a day has changed their mind, so
    this is what can take a rejection back. The cost of getting it wrong is
    contacting someone who refused, hence the narrow reading: anything unclear
    is not an agreement, and the rejection stands.
    """
    if any(
        # tokenize() does not fold a curly apostrophe, and "don't call" is not
        # one to miss because of how the transcript was exported.
        _OPT_OUT_MATCHER.find(tokenize(seg.text.replace("\u2019", "'")))
        for seg in transcript.segments
    ):
        # An opt-out is final. "Tuesday works" may even be the removal date.
        return {}
    return {
        seg.speaker.lower(): (seg.index, match.start)
        for seg in transcript.segments
        if seg.role is SpeakerRole.PROSPECT
        for match in _OUTCOME_MATCHER.find(tokenize(seg.text))
        if match.phrase in SLOT_AGREEMENT_PHRASES and _is_agreement(seg.text, match)
    }


def _is_agreement(text: str, match: PhraseMatch) -> bool:
    """Whether "Tuesday works" is the statement itself.

    It has to open its clause, which rules out "I don't think Tuesday works",
    "I'll see if Tuesday works" and "I told Gong Tuesday works" without a list
    of every way to say something other than yes.
    """
    clause = _clause_of(text, match)
    if clause.is_question or not SLOT_LEAD_INS.issuperset(clause.before):
        return False
    if (NEGATORS | {"if", "unless"}) & set(clause.after):
        return False
    # "Tuesday works for Gong" is somebody else's meeting.
    return clause.after[:1] != ["for"] or clause.after[1:2] in (
        ["me"], ["us"], ["my"], ["our"]
    )


# The seller judging the prospect: "you're", "we're" or "your team is" not a fit.
# "It's not a fit" is left out, because a rep says that just as readily when
# repeating what the prospect told them.
_SELLER_VERDICT = re.compile(
    rf"\b(?:youre|you(?: guys| folks)? are|were|we are|your (?:\w+ ){{1,3}}(?:is|are))"
    rf"{_HEDGE}$"
)
_FOR_THE_SELLER = re.compile(r"\b(?:for|fit) (?:us|our)\b")
# Lead-ins that contain a relay cue but introduce the rep's own view.
_OWN_VIEW = re.compile(r"\b(?:i (?:think|feel)|(?:with|tell|to) you)\b")


def _is_seller_declining(text: str, match: PhraseMatch) -> bool:
    """Whether the rep turned the prospect down, as opposed to relaying a "no".

    Only the fit phrases qualify: "not interested" from a rep is the prospect's
    position ("so you're not interested?"). Only a plain verdict counts, since
    the prospect goes on to agree a day, which is what follows a rep relaying a
    rejection far more often than a rep closing the deal.
    """
    if match.key != CallOutcomeLabel.NOT_A_FIT.value:
        return False
    sentence = _clause_of(text, match, _SENTENCE_BREAK)
    if sentence.is_question or "if" in sentence.before:
        return False

    clause = _clause_of(text, match)
    before = " ".join(clause.before)
    verdict = _SELLER_VERDICT.search(before)
    if verdict and verdict[0].startswith("were") and "we're" not in text.lower():
        # tokenize() folds "we're" into "were": "some teams were not a fit".
        verdict = None
    judged = " ".join([*tokenize(match.phrase), *clause.after])
    if verdict is None and not _FOR_THE_SELLER.search(judged):
        return False
    lead_in = before[:verdict.start()] if verdict else before
    return (RELAY_CUES | NEGATORS).isdisjoint(_OWN_VIEW.sub("", lead_in).split())


def _is_taken_back(
    seg: TranscriptSegment, match: PhraseMatch, agreements: dict[str, Position]
) -> bool:
    """Whether a rejection was reversed later in the call by whoever holds it."""
    agreed: Position | None = None
    if seg.role is SpeakerRole.PROSPECT:
        agreed = agreements.get(seg.speaker.lower())
    elif seg.role is SpeakerRole.REP and not _is_seller_declining(seg.text, match):
        # Relayed on behalf of a prospect. Their own words, if they said it
        # themselves, are checked separately.
        agreed = max(agreements.values(), default=None)
    return agreed is not None and agreed > (seg.index, match.start)


def _is_polite_close(
    transcript: Transcript,
    seg: TranscriptSegment,
    match: PhraseMatch,
    agreements: dict[str, Position],
) -> bool:
    """Whether "no, thank you" only declines something extra after a booking.

    "Tuesday works." / "Anything else?" / "No, thank you." ends a good call. It
    has to come in the turn the speaker agreed the day in, or their next one;
    any later and it may well be answering "shall I still book it?".
    """
    speaker = seg.speaker.lower()
    agreed = agreements.get(speaker)
    if match.phrase != "no thank you" or agreed is None:
        return False
    if agreed > (seg.index, match.start):
        return False
    since = transcript.segments[agreed[0]:seg.index + 1]
    turns = [name for name, _ in groupby(s.speaker.lower() for s in since)]
    return turns.count(speaker) <= 2


def classify_outcome(transcript: Transcript) -> CallOutcome:
    """Determine what the call actually resulted in."""
    segments = transcript.segments
    if not segments:
        return CallOutcome(label=CallOutcomeLabel.NO_CLEAR_OUTCOME, confidence=0.0)

    closing_start = int(len(segments) * (1.0 - _CLOSING_FRACTION))
    scores: dict[str, float] = defaultdict(float)
    evidence: dict[str, list[Evidence]] = defaultdict(list)

    agreements = slot_agreements(transcript)
    said_at: dict[Position, Evidence] = {}
    # (in the prospect's own words, phrase weight, evidence)
    taken_back: list[tuple[bool, float, Evidence]] = []
    rejection_stands = False

    for seg in segments:
        tokens = tokenize(seg.text)
        for match in _OUTCOME_MATCHER.find(tokens):
            label: str = match.key  # type: ignore[assignment]
            weight = match.weight

            # A rejection aimed at a date, at another vendor or at "anything
            # else?" is not a rejection of the offering, and a rejection
            # outranks every positive outcome, so letting one through costs the
            # whole call's classification.
            if CallOutcomeLabel(label) in REJECTION_OUTCOMES and (
                _rejection_targets_a_schedule(seg.text, match)
                or _is_between_prospect_and_vendor(seg.text, match)
                or _is_polite_close(transcript, seg, match, agreements)
            ):
                continue

            if seg.index >= closing_start:
                weight *= _CLOSING_BOOST
            # "Send me the deck" from the prospect is a real request; the rep
            # offering to send something is not an outcome on its own.
            if label == "information_requested" and seg.role is SpeakerRole.REP:
                weight *= 0.5
            scores[label] += weight
            found = Evidence(
                segment_index=seg.index,
                quote=truncate_quote(seg.text),
                speaker=seg.speaker,
                role=seg.role,
                start_s=seg.start_s,
                matched_phrase=match.phrase,
            )
            evidence[label].append(found)
            said_at[seg.index, match.start] = found

            if CallOutcomeLabel(label) in REJECTION_OUTCOMES:
                if _is_taken_back(seg, match, agreements):
                    taken_back.append(
                        (seg.role is SpeakerRole.PROSPECT, match.weight, found)
                    )
                else:
                    rejection_stands = True

    if not scores:
        return CallOutcome(label=CallOutcomeLabel.NO_CLEAR_OUTCOME, confidence=0.35)

    def rank(label: str) -> tuple[int, float]:
        return (_OUTCOME_PRECEDENCE.get(label, 0), scores[label])

    best = max(scores, key=rank)
    superseded: Evidence | None = None
    agreement: Evidence | None = None
    if taken_back and not rejection_stands:
        # Every rejection was reversed, so none may decide the call. What is
        # left always includes the booking that reversed them.
        best = max(
            (key for key in scores if CallOutcomeLabel(key) not in REJECTION_OUTCOMES),
            key=rank,
        )
        # Quote the prospect over the rep, then the plainest refusal: a closing
        # "no thank you" must not hide the "not interested" before it.
        superseded = max(taken_back, key=lambda item: item[:2])[2]
        agreement = said_at[
            agreements.get(superseded.speaker.lower(), max(agreements.values()))
        ]

    shown = evidence[best][:3]
    if agreement is not None and agreement not in shown:
        # It is why the call is not a rejection, so show it even when the label
        # is another one or earlier matches crowd it out.
        shown = [*shown[:2], agreement]

    total = sum(scores.values())
    # Confidence blends share-of-evidence with absolute strength, so a single
    # weak match does not report 100% just for being unopposed.
    share = scores[best] / total if total else 0.0
    confidence = min(0.97, 0.45 * share + 0.55 * min(1.0, scores[best] / 1.5))

    return CallOutcome(
        label=CallOutcomeLabel(best),
        confidence=round(confidence, 3),
        evidence=shown,
        superseded_rejection=superseded,
    )


def summarise(
    transcript: Transcript,
    signals: list[Signal],
    objections: list[Objection],
    outcome: CallOutcome,
    lead_score: LeadScore,
    talk: TalkMetrics,
) -> CallSummary:
    """Build a skimmable summary.

    Extractive, not generative: every quote is verbatim from the transcript.
    A hallucinated summary of a sales call is worse than no summary, because
    a rep will act on it.
    """
    band = lead_score.band.value
    outcome_text = outcome.label.value.replace("_", " ")
    headline = (
        f"{band.capitalize()} lead ({lead_score.score:.0f}/100) — {outcome_text}."
    )

    bullets: list[str] = []

    top_signals = [s for s in signals if s.strength >= 0.5][:3]
    if top_signals:
        bullets.append(
            "Qualification signals: "
            + ", ".join(s.label.lower() for s in top_signals)
            + "."
        )
    else:
        bullets.append("No strong qualification signals were detected.")

    unaddressed = [o for o in objections if not o.addressed]
    if unaddressed:
        bullets.append(
            f"{len(unaddressed)} unaddressed objection(s): "
            + ", ".join(o.category.value for o in unaddressed)
            + "."
        )
    elif objections:
        bullets.append(
            f"{len(objections)} objection(s) raised, all addressed on the call."
        )

    if talk.prospect_talk_ratio > 0:
        bullets.append(
            f"Talk balance: rep {talk.rep_talk_ratio:.0%} / prospect "
            f"{talk.prospect_talk_ratio:.0%}, with "
            f"{talk.question_count_rep} discovery question(s) from the rep."
        )

    if lead_score.risks:
        bullets.append(
            "Risks: "
            + ", ".join(r.value.replace("_", " ") for r in lead_score.risks[:3])
            + "."
        )

    return CallSummary(
        headline=headline,
        bullets=bullets,
        key_quotes=_key_quotes(signals, objections, outcome),
    )


def _key_quotes(
    signals: list[Signal], objections: list[Objection], outcome: CallOutcome
) -> list[Evidence]:
    """The handful of lines that most justify the analysis, deduplicated."""
    candidates: list[tuple[float, Evidence]] = []
    for signal in signals[:4]:
        candidates.extend((signal.strength, ev) for ev in signal.evidence[:1])
    for objection in objections[:3]:
        candidates.extend((objection.severity, ev) for ev in objection.evidence[:1])
    candidates.extend((0.95, ev) for ev in outcome.evidence[:1])

    seen: set[int] = set()
    quotes: list[Evidence] = []
    for _, evidence in sorted(candidates, key=lambda item: item[0], reverse=True):
        if evidence.segment_index in seen:
            continue
        seen.add(evidence.segment_index)
        quotes.append(evidence)
        if len(quotes) >= 5:
            break
    return quotes


def recommend_actions(
    lead_score: LeadScore,
    signals: list[Signal],
    objections: list[Objection],
    outcome: CallOutcome,
) -> list[NextAction]:
    """Rules that convert the analysis into a prioritised to-do list.

    Ordering is P0 first, then by urgency. The rules are intentionally few and
    legible -- a rep should be able to predict what the system will tell them,
    which is what makes them trust it when it says something unexpected.
    """
    actions: list[NextAction] = []
    signal_types = {s.type for s in signals}

    if outcome.label in REJECTION_OUTCOMES:
        actions.append(NextAction(
            action="Mark the lead closed-lost and record the disqualification reason",
            priority=ActionPriority.P2,
            # Either side may have: a seller can decline the deal too.
            rationale="The deal was explicitly turned down on this call.",
            due_within_hours=72,
        ))
        return actions

    if outcome.label is CallOutcomeLabel.GATEKEEPER_ONLY:
        actions.append(NextAction(
            action="Identify and route to the actual decision maker",
            priority=ActionPriority.P1,
            rationale="The call reached a gatekeeper rather than a buyer.",
            due_within_hours=48,
        ))
        return actions

    if outcome.label is CallOutcomeLabel.MEETING_BOOKED:
        actions.append(NextAction(
            action="Send the calendar invite with a written agenda",
            priority=ActionPriority.P0,
            rationale="A meeting was agreed; confirming it in writing protects "
                      "against no-shows.",
            due_within_hours=4,
        ))
    elif RiskFlag.NO_NEXT_STEP in lead_score.risks and lead_score.band in (
        LeadBand.HOT, LeadBand.WARM
    ):
        actions.append(NextAction(
            action="Propose a specific next meeting time by email today",
            priority=ActionPriority.P0,
            rationale="A qualified call ended without an agreed next step, which "
                      "is the most common way warm leads go cold.",
            due_within_hours=8,
        ))

    if outcome.label is CallOutcomeLabel.INFORMATION_REQUESTED:
        actions.append(NextAction(
            action="Send the requested material with a summary of their stated needs",
            priority=ActionPriority.P0,
            rationale="The prospect asked for information; responding same-day "
                      "keeps momentum.",
            due_within_hours=6,
        ))

    for objection in objections:
        if objection.addressed or objection.severity < 0.55:
            continue
        actions.append(NextAction(
            action=f"Follow up on the unaddressed {objection.category.value} objection",
            priority=(
                ActionPriority.P0 if objection.severity >= 0.8 else ActionPriority.P1
            ),
            rationale=objection.suggested_response,
            due_within_hours=24 if objection.severity >= 0.8 else 48,
        ))

    if RiskFlag.NO_DECISION_MAKER in lead_score.risks:
        actions.append(NextAction(
            action="Map the buying committee and request an introduction to the "
                   "economic buyer",
            priority=ActionPriority.P1,
            rationale="No decision-making authority was established on this call.",
            due_within_hours=48,
        ))

    if RiskFlag.BUDGET_UNCONFIRMED in lead_score.risks and lead_score.band in (
        LeadBand.HOT, LeadBand.WARM
    ):
        actions.append(NextAction(
            action="Confirm budget ownership and approval process",
            priority=ActionPriority.P1,
            rationale="The lead looks qualified on need but budget is unverified.",
            due_within_hours=72,
        ))

    if SignalType.COMPETITOR in signal_types and not any(
        o.category is ObjectionCategory.COMPETITOR for o in objections
    ):
        actions.append(NextAction(
            action="Send a targeted comparison against the incumbent",
            priority=ActionPriority.P2,
            rationale="A competitor was referenced but not raised as a blocker.",
            due_within_hours=72,
        ))

    if not actions:
        actions.append(NextAction(
            action="Log the call and schedule a nurture touch",
            priority=ActionPriority.P2,
            rationale="No urgent follow-up was identified from this conversation.",
            due_within_hours=120,
        ))

    order = {ActionPriority.P0: 0, ActionPriority.P1: 1, ActionPriority.P2: 2}
    actions.sort(key=lambda a: (order[a.priority], a.due_within_hours))
    return actions[:6]


def compute_talk_metrics(transcript: Transcript) -> TalkMetrics:
    """Conversation dynamics, computed from words rather than time.

    Word counts are used because most transcripts lack reliable per-segment
    timings, and word share is a good proxy for time share at conversational
    speeds.
    """
    rep_words = prospect_words = 0
    rep_questions = prospect_questions = 0
    longest_monologue = 0
    current_monologue = 0
    turns = 0
    previous_speaker: str | None = None

    for seg in transcript.segments:
        if seg.speaker != previous_speaker:
            turns += 1
            previous_speaker = seg.speaker

        question = is_question(seg.text)
        if seg.role is SpeakerRole.REP:
            rep_words += seg.word_count
            rep_questions += question
            current_monologue += seg.word_count
            longest_monologue = max(longest_monologue, current_monologue)
        else:
            current_monologue = 0
            if seg.role is SpeakerRole.PROSPECT:
                prospect_words += seg.word_count
                prospect_questions += question

    total = rep_words + prospect_words
    return TalkMetrics(
        rep_talk_ratio=round(rep_words / total, 4) if total else 0.0,
        prospect_talk_ratio=round(prospect_words / total, 4) if total else 0.0,
        longest_rep_monologue_words=longest_monologue,
        question_count_rep=rep_questions,
        question_count_prospect=prospect_questions,
        turn_count=turns,
        segments_analysed=len(transcript.segments),
    )


def extract_topics(transcript: Transcript, limit: int = 10) -> list[str]:
    """Salient topics via stopword-filtered bigram and unigram frequency.

    Bigrams are preferred because "data migration" is a topic and "data" is
    not. A unigram only survives if it is frequent and not already covered by
    a selected bigram.
    """
    tokens = [t for t in tokenize(transcript.text) if t not in STOPWORDS and len(t) > 2]
    if not tokens:
        return []

    # Thresholds scale with transcript length. A fixed "appears 3+ times" bar
    # returns almost nothing on a five-minute call and floods a long one.
    unigram_floor = max(2, len(tokens) // 120)
    bigram_floor = max(2, len(tokens) // 300)

    bigrams = Counter(
        f"{a} {b}" for a, b in pairwise(tokens)
    )
    unigrams = Counter(tokens)

    topics: list[str] = []
    covered: set[str] = set()

    for phrase, count in bigrams.most_common(limit * 3):
        if count < bigram_floor:
            break
        topics.append(phrase)
        covered.update(phrase.split())
        if len(topics) >= limit:
            return topics

    for word, count in unigrams.most_common(limit * 3):
        if len(topics) >= limit:
            break
        if count < unigram_floor or word in covered:
            continue
        topics.append(word)

    return topics[:limit]
