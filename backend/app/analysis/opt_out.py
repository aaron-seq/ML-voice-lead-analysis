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
_ME = (
    r"(?:me|us|here|(?:my|our|this) (?:number|phone|cell phone|mobile|cell|line|office"
    r"|home|house|team|company|business|shop))"
)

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
_REQUEST = (
    r"(?=$| (?:again|anymore|any more|ever|back|please|now|or|and|at all|so often"
    r"|every (?:day|week|month))\b)"
)
_LIST = (
    r"(?:your|the|our|this|that|these|any|all|every|whatever) (?:\w+ ){0,3}"
    r"(?:lists?|database|books|records|sheet|system)"
)
_DETAILS = (
    r"(?:(?:my|our) (?:\w+ )?(?:number|details|name|email|email address|contact info"
    r"|information)|this number|our company)"
)

# Somebody describing what others do, or refuse to do.
_NOT_A_HABIT = "".join(
    rf"(?<!\b{who} )"
    for who in (
        "i", "we", "they", "who", "why", "people", "customers", "vendors",
        "suppliers", "providers", "leads", "reps", "clients", "users", "agents",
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
    r"\bnot (?:(?:wish|want|like) )?to be (?:called|contacted|emailed)\b",
    rf"\bnot (?:to )?{_REACH} {_ME} (?:again|anymore|any more)\b",
    rf"\b(?:dont|do not) want (?:you|anyone|anybody)(?: \w+)? {_REACHING}\b",
    r"\bstop (?:your|the|these|with the) (?:calls|emails)\b",
    r"\bstop (?:bothering|harassing|spamming) (?:me|us)\b",
    # "I don't want any more calls", but not "... calls going unanswered".
    r"\b(?:dont|do not|not) want (?:(?:you|to|be|get|receive|any|more|anymore|your"
    r"|these|further|sales|cold|marketing) )*"
    r"(?:calls?|calling|called|contact|contacted|emails?|emailed)"
    r"(?=$| (?:from|again|anymore|any more|please|at all|or|and|me|us)\b)",
    r"\bno (?:more|further) (?:(?:sales|cold|marketing) )?(?:calls|emails|contact)"
    r"(?=$| (?:please|from|or|and|to (?:me|us))\b)",
    rf"(?<!nt )(?<!not ){_NOT_ABOUT_OTHERS}\b(?:stop|quit) {_REACHING}"
    rf"(?: (?:or|and) {_REACHING})? {_ME}\b",
    # Without "me" it needs a listener: "we had to stop calling" is their own story.
    rf"(?:^(?:(?!(?:i|we|they|he|she)\b)\w+ ){{0,6}}|\byou (?:\w+ ){{0,4}})"
    rf"(?:stop|quit) {_REACHING}{_REQUEST}",
    rf"\b(?:tak(?:e|ing)|get|cross|strike) (?:me|us|{_DETAILS}) (?:off|out)(?: of)?"
    rf"(?=$| (?:please|now|immediately|{_LIST})\b)",
    rf"\b(?:remove|delete|erase) (?:me|us|{_DETAILS})"
    rf"(?=$| (?:please|now|immediately|completely|and (?:dont|do not|never|stop))\b"
    r"| from (?:your|these|all|any|(?:\w+ ){0,3}(?:lists?|database|records|system))\b)",
    # "I asked to be taken off your list", "have me removed from your database".
    rf"\b(?:i|we|id|wed|me|us)\b(?: \w+){{0,5}} (?:taken off|removed from)(?: of)?"
    rf" {_LIST}\b",
    # The seller's do-not-call list. "Is it a problem that we're on ..." is not one.
    rf"\b(?:put|add) (?:me|us|{_DETAILS}) (?:on|to) (?:\w+ ){{1,3}}do not"
    r" (?:call|contact)\b",
    r"\b(?:i want to be|im|i am|^were|^we are) on (?:\w+ ){1,3}do not call"
    r" (?:list|registry)\b",
    r"^(?:(?:please|just|and|so|no|ok|then) )*(?:dont|do not|never) (?:ever )?"
    r"(?:reach out|follow up|bother (?:calling|emailing))"
    r"(?: back| (?:to |with )?(?:me|us))?(?=$| (?:again|anymore|any more|please)\b)",
    r"\b(?:stop|quit) (?:reaching out"
    r"|sending (?:me|us) (?:\w+ )?(?:emails?|texts?|messages))"
    r"(?=$| (?:to (?:me|us)|please)\b)",
    rf"\bi said (?:stop|quit) {_REACHING}\b",
    r"\b(?:dont|do not) want to hear from (?:you|your)\b",
    r"\bopt (?:me|us) out\b",
    r"\bunsubscribe (?:me|us)\b|^(?:please |just )*unsubscribe$",
    r"\b(?:i|we|id|wed) (?:\w+ ){0,3}(?:opt out|unsubscribe)"
    r"(?=$| (?:please|now|(?:from|of) (?:your|these|this|all|any|further))\b)",
    r"^(?:\w+ ){0,3}?(?<!will we )(?<!to )(?<!ill )(?:lose|forget) (?:my|this) number\b",
    r"(?<!nt )\bleave (?:me|us) alone\b",
)))

# The rep agreeing to it. An offer or a question is not enough.
_REP_CONFIRMS = re.compile(
    r"^(?!.*\b(?:if|unless|whether|or|should|shall|can|could|want|like)\b).*"
    r"\b(?:(?:take|taking|taken) (?:you|your \w+) off"
    r"|(?:remove|removing|removed) (?:you|your \w+) from)"
    r" (?:our|my|the|this|that|any|all|every) (?:(?:call|calling|contact|mailing|email"
    r"|marketing|phone) )?(?:lists?|database|books|records|system)\b"
)

# Every pattern above needs one of these. Most of what is said has none, and
# looking for them first halves the time a call takes.
OPT_OUT_WORDS = frozenset({
    "dont", "not", "never", "no", "stop", "quit", "take", "taking", "taken", "get",
    "cross", "strike", "remove", "removing", "removed", "delete", "erase", "opt",
    "unsubscribe", "lose", "forget", "leave",
})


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
