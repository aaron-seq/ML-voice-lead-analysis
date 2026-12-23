"""Requests not to be contacted: "stop calling me", "take us off your list".

Kept apart from the other phrases because the cost of a miss is different.
Somebody gets called who asked not to be. An opt-out ends the call's outcome by
itself, and nothing said later takes it back.

These are patterns rather than phrases, because people combine the parts freely
("don't ever ring this number again") and because the same words are common in
ordinary talk: "why don't you call me tomorrow", "they never call us back".
"""

from __future__ import annotations

import re

from app.analysis.text import PhraseMatch

_REACH = r"(?:call|ring|phone|contact|email|text)"
_REACHING = r"(?:calling|ringing|phoning|contacting|emailing|texting)"
_ME = r"(?:me|us|here|this number|(?:my|our) (?:number|phone|mobile|cell|office|team))"

# After "don't call me": a limit on when, or something to send, is no opt-out.
_NOT_LIMITED = (
    r"(?! (?:the|a|an|that|before|until|till|after|during|between|today|tomorrow"
    r"|tonight|now|yet|if|unless|when|while|first|early|late|names"
    r"|(?:this|next) (?:week|month|quarter|morning|afternoon|evening)"
    r"|(?:on |at |in |this |next )?(?:monday|tuesday|wednesday|thursday|friday"
    r"|saturday|sunday|january|february|march|april|may|june|july|august"
    r"|september|october|november|december))\b)"
)
# After "don't call" with nobody named: only what makes it a request.
_REQUEST = r"(?=$| (?:again|anymore|any more|ever|back|please|or|and|at all)\b)"
_LIST = (
    r"(?:your|the|our|this|that|these|any|all|every|whatever) (?:\w+ ){0,3}"
    r"(?:lists?|database|books|records|sheet|system)"
)
_DETAILS = r"(?:my|our) (?:\w+ )?(?:number|details|name|email|contact info)"

# Somebody describing what others do, or refuse to do.
_NOT_A_HABIT = "".join(
    rf"(?<!\b{who} )"
    for who in (
        "i", "we", "they", "who", "why", "people", "customers", "vendors",
        "suppliers", "providers",
    )
)
_NOT_ABOUT_OTHERS = "".join(
    rf"(?<!\b{who} to )"
    for who in ("them", "people", "customers", "clients", "users", "everyone")
)

_PROSPECT_OPT_OUT = re.compile("|".join((
    rf"{_NOT_A_HABIT}\b(?:dont|do not|not to|(?<!\byou )never)"
    rf"(?:(?: you)? (?:ever|dare)| please)*"
    rf" {_REACH}(?: (?:or|and) {_REACH})?(?: {_ME}\b{_NOT_LIMITED}|{_REQUEST})",
    r"\bnot to be (?:called|contacted|emailed)\b",
    # "I don't want any more calls", but not "... calls going unanswered".
    r"\b(?:dont|do not|not) want (?:(?:you|to|be|get|receive|any|more|anymore|your"
    r"|these|further) )*(?:calls?|calling|called|contact|contacted|emails?|emailed)"
    r"(?=$| (?:from|again|anymore|any more|please|at all|or|and|me|us)\b)",
    r"\bno more (?:calls|emails|contact)(?=$| (?:please|from|or|and|to (?:me|us))\b)",
    rf"(?<!nt )(?<!not ){_NOT_ABOUT_OTHERS}\b(?:stop|quit) {_REACHING}"
    rf"(?: (?:or|and) {_REACHING})? {_ME}\b",
    # Without "me" it needs a listener: "we had to stop calling" is their own story.
    rf"(?:^(?:(?!(?:i|we|they|he|she)\b)\w+ ){{0,6}}|\byou (?:\w+ ){{0,4}})"
    rf"(?:stop|quit) {_REACHING}{_REQUEST}",
    rf"\btak(?:e|ing) (?:me|us|{_DETAILS}) off"
    rf"(?=$| (?:please|now|immediately|{_LIST})\b)",
    rf"\b(?:remove|delete|erase) (?:me|us|{_DETAILS})\b",
    r"\bunsubscribe (?:me|us)\b|^(?:please |just )*unsubscribe$",
    r"\b(?:i|we|id|wed) (?:\w+ ){0,3}(?:opt out|unsubscribe)"
    r"(?=$| (?:please|now|(?:from|of) (?:your|these|this|all|any|further))\b)",
    r"\b(?:lose|forget) (?:my|our|this) number\b",
    r"(?<!nt )\bleave (?:me|us) alone\b",
)))

# The rep agreeing to it. An offer or a question is not enough.
_REP_CONFIRMS = re.compile(
    r"^(?!.*\b(?:if|unless|whether|or|should|shall|can|could|want|like)\b).*"
    r"\b(?:(?:take|taking|taken) (?:you|your \w+) off"
    r"|(?:remove|removing|removed) (?:you|your \w+) from)"
    rf" {_LIST}\b"
)


def find_opt_out(clause: str, *, by_rep: bool) -> re.Match[str] | None:
    """The opt-out in ``clause``, given as tokens joined by single spaces."""
    return (_REP_CONFIRMS if by_rep else _PROSPECT_OPT_OUT).search(clause)


def as_phrase_match(
    found: re.Match[str], offset: int, words: list[re.Match[str]], key: str
) -> PhraseMatch:
    """``found`` as a match over the whole text, quoting it as it was written."""
    start = offset + found.string.count(" ", 0, found.start())
    end = start + found[0].strip().count(" ") + 1
    spoken = words[start].string[words[start].start():words[end - 1].end()]
    return PhraseMatch(phrase=spoken, weight=0.95, start=start, end=end, key=key)
