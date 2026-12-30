"""Engine behaviour: sentiment, signals, objections, scoring and outcomes.

These tests encode the product's judgements. When a weight changes, the ones
that fail should be the ones describing behaviour that genuinely changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.analysis import lexicons, scoring
from app.analysis.diarization import infer_roles
from app.analysis.engine import AnalysisEngine
from app.analysis.parsing import parse_transcript
from app.analysis.scoring import WEIGHTS
from app.analysis.sentiment import LexiconSentimentAnalyzer
from app.analysis.signals import detect_objections, detect_signals
from app.analysis.text import PhraseMatcher, is_question, tokenize
from app.domain.models import (
    CallOutcomeLabel,
    LeadBand,
    ObjectionCategory,
    RiskFlag,
    SignalType,
    SpeakerRole,
    Transcript,
)
from tests.conftest import OBJECTION_CALL, QUALIFIED_CALL, REJECTION_CALL, SHORT_CALL


def analyse(engine: AnalysisEngine, text: str):
    return engine.analyse_text(text, call_id="t")[1]


# -- Text primitives ------------------------------------------------------


class TestPhraseMatcher:
    def test_matches_multi_word_phrases(self):
        matcher = PhraseMatcher([("we have budget", 1.0, "budget")])
        assert len(matcher.find(tokenize("so we have budget for this"))) == 1

    def test_prefers_the_longest_phrase(self):
        matcher = PhraseMatcher([
            ("interested", 0.5, "short"),
            ("not interested", 0.9, "long"),
        ])
        matches = matcher.find(tokenize("I am not interested"))
        assert len(matches) == 1
        assert matches[0].key == "long"

    def test_skips_a_single_function_word(self):
        """'send it over' is the same commitment as 'send over'."""
        matcher = PhraseMatcher([("send over", 1.0, "next_step")])
        matches = matcher.find(tokenize("I'll send it over tomorrow"))
        assert len(matches) == 1
        assert matches[0].skips == 1

    def test_does_not_skip_two_tokens(self):
        matcher = PhraseMatcher([("send over", 1.0, "next_step")])
        assert matcher.find(tokenize("send the signed contract over")) == []

    def test_does_not_skip_content_words(self):
        matcher = PhraseMatcher([("budget approved", 1.0, "budget")])
        assert matcher.find(tokenize("budget not approved")) == []

    def test_respects_word_boundaries(self):
        matcher = PhraseMatcher([("cost", 1.0, "budget")])
        assert matcher.find(tokenize("he wore a costume")) == []


class TestQuestionDetection:
    @pytest.mark.parametrize("text", [
        "What does it cost?", "how much is it", "Can it integrate with Snowflake",
        "Is that right?",
    ])
    def test_detects_questions(self, text):
        assert is_question(text)

    @pytest.mark.parametrize("text", ["That sounds good.", "We use Airflow."])
    def test_ignores_statements(self, text):
        assert not is_question(text)


# -- Sentiment ------------------------------------------------------------


class TestSentiment:
    @pytest.fixture
    def analyzer(self):
        return LexiconSentimentAnalyzer()

    def test_positive_and_negative_text_separate(self, analyzer):
        assert analyzer.score_text("This is excellent, I love it") > 0.3
        assert analyzer.score_text("This is terrible and frustrating") < -0.3

    def test_negation_flips_polarity(self, analyzer):
        assert analyzer.score_text("this is great") > 0
        assert analyzer.score_text("this is not great") < 0

    def test_negation_dampens_as_well_as_flips(self, analyzer):
        """'not bad' is mildly positive, not as strong as 'good'."""
        assert 0 < analyzer.score_text("not bad") < analyzer.score_text("good")

    def test_intensifiers_amplify(self, analyzer):
        assert analyzer.score_text("very good") > analyzer.score_text("good")

    def test_downtoners_reduce(self, analyzer):
        assert analyzer.score_text("slightly good") < analyzer.score_text("good")

    def test_neutral_text_scores_near_zero(self, analyzer):
        assert abs(analyzer.score_text("The meeting is on Tuesday")) < 0.2

    def test_scores_stay_in_range(self, analyzer):
        extreme = " ".join(["amazing excellent perfect fantastic"] * 40)
        assert -1.0 <= analyzer.score_text(extreme) <= 1.0

    def test_per_role_sentiment_is_separated(self, engine):
        analysis = analyse(engine, QUALIFIED_CALL)
        assert analysis.sentiment.prospect is not None
        assert analysis.sentiment.rep is not None


# -- Diarisation ----------------------------------------------------------


class TestRoleInference:
    def test_explicit_labels_are_honoured(self):
        transcript = infer_roles(parse_transcript(QUALIFIED_CALL))
        roles = {s.speaker.lower(): s.role for s in transcript.segments}
        assert roles["rep"] is SpeakerRole.REP
        assert roles["prospect"] is SpeakerRole.PROSPECT

    def test_one_named_side_implies_the_other(self):
        transcript = infer_roles(parse_transcript(
            "Sales: Hi, I'm calling from Northwind about your data stack.\n"
            "Dana: We already use something for that.\n"
            "Sales: Understood, what are you running?\n"
            "Dana: Airflow, mostly.\n"
        ))
        roles = {s.speaker.lower(): s.role for s in transcript.segments}
        assert roles["sales"] is SpeakerRole.REP
        assert roles["dana"] is SpeakerRole.PROSPECT

    def test_undiarised_transcript_yields_unknown_roles(self):
        transcript = infer_roles(parse_transcript(
            "We talked about pricing. It went well. They seemed interested."
        ))
        assert all(s.role is SpeakerRole.UNKNOWN for s in transcript.segments)


    @pytest.mark.parametrize(("ann", "bob"), [
        ("customer", "agent"), ("agent", "customer"),
        ("customer", None), (None, "agent"),  # one declared side implies the other
    ])
    def test_a_declared_role_beats_what_the_words_suggest(self, ann, bob):
        """Ann asks the questions, which reads as the rep unless the file says."""
        turns = [
            ("Ann", ann, "What does it cost, and how does it work?"),
            ("Bob", bob, "It is ten a month."),
            ("Ann", None, "What about support?"),
        ]
        transcript = infer_roles(parse_transcript(json.dumps([
            {"speaker": speaker, "role": role, "text": text}
            for speaker, role, text in turns
        ])))
        sides = (
            [SpeakerRole.REP, SpeakerRole.PROSPECT] if ann == "agent"
            else [SpeakerRole.PROSPECT, SpeakerRole.REP]
        )
        assert [s.role for s in transcript.segments] == [*sides, sides[0]]
        assert infer_roles(transcript) == transcript


def _labelled(*labels: str) -> Transcript:
    """One equal-length line per speaker label."""
    return parse_transcript(json.dumps({
        "segments": [
            {"speaker": label, "text": "one two three four five six"}
            for label in labels
        ],
    }))


class TestExplicitLabels:
    """A label states a side in whole words. Matching substrings read "lead"
    in Leadbetter and "rep" in Prep Cook, and with the last match winning,
    both people on a call could come out on the same side."""

    @staticmethod
    def role_of(label: str) -> SpeakerRole:
        """The label's own role, with two others present so that nothing can
        be inferred from being the only other speaker."""
        return infer_roles(_labelled(label, "Rep", "Prospect")).segments[0].role

    @pytest.mark.parametrize("label", [
        "Rep", "rep_1", "REP2", "AGENT-01", "Sales", "Sales Engineer",
        "Sales Lead", "Lead Sales Engineer", "Sales Representative",
        "Representative", "SalesRep", "Saleswoman", "Agents", "Customer Success",
        "Customer Success Manager", "customer_success_1", "Client Services",
        "Customer Service Rep", "Customer Support Agent",
    ])
    def test_seller_side_labels(self, label):
        assert self.role_of(label) is SpeakerRole.REP

    @pytest.mark.parametrize("label", [
        "Prospect", "Prospect 2", "prospect_2", "Customer 2", "CLIENT-03",
        "Buyer", "Lead", "Lead 1", "Clients", "Prospect - Head of Sales",
        "Prospect (Customer Success Manager)",
    ])
    def test_buyer_side_labels(self, label):
        assert self.role_of(label) is SpeakerRole.PROSPECT

    @pytest.mark.parametrize("label", [
        "Jim Leadbetter", "Prep Cook", "Misrepresented", "Salesforce Admin",
        "Thérep", "spk_0", "Speaker 1",
        # Either side of the call can have one of these.
        "Engineering Lead",
        # Names both sides, so it settles neither.
        "Customer VP Sales", "Buyer's Agent",
    ])
    def test_labels_that_do_not_state_a_side(self, label):
        assert self.role_of(label) is SpeakerRole.UNKNOWN

    @pytest.mark.parametrize(("seller", "buyer"), [
        ("Sales Lead", "Prospect"),
        ("Customer Success Manager", "Customer"),
        ("Rep", "Jim Leadbetter"),
        ("Prep Cook", "Prospect"),
        ("Sales", "Customer VP Sales"),
    ])
    def test_two_speakers_never_land_on_the_same_side(self, seller, buyer):
        transcript = infer_roles(_labelled(seller, buyer))
        assert [s.role for s in transcript.segments] == [
            SpeakerRole.REP, SpeakerRole.PROSPECT,
        ]


# -- Typographic apostrophes ----------------------------------------------

EXAMPLES = Path(__file__).resolve().parents[3] / "examples" / "transcripts"


class TestTypographicApostrophes:
    """Word, macOS and many dialers write U+2019 where the lexicons have '."""

    APOSTROPHES = pytest.mark.parametrize("mark", ["\u2018", "\u2019", "\u02bc"])

    @APOSTROPHES
    def test_tokens_match_the_straight_form(self, mark):
        assert tokenize(f"We don{mark}t, I{mark}ll") == tokenize("We don't, I'll")

    @APOSTROPHES
    def test_negation_is_still_seen(self, mark):
        transcript = infer_roles(parse_transcript(
            f"Rep: What about budget?\nProspect: We don{mark}t have budget approved.\n"
        ))
        assert SignalType.BUDGET not in {s.type for s in detect_signals(transcript)}

    @pytest.mark.parametrize("path", sorted(EXAMPLES.iterdir()), ids=lambda p: p.name)
    def test_examples_analyse_the_same_either_way(self, engine, path):
        straight = path.read_text(encoding="utf-8")
        assert "'" in straight
        a = analyse(engine, straight)
        b = analyse(engine, straight.replace("'", "\u2019"))
        assert (b.lead_score, b.outcome.label) == (a.lead_score, a.outcome.label)
        assert [s.strength for s in b.signals] == [s.strength for s in a.signals]

    def test_quotes_keep_the_original_character(self, engine):
        analysis = analyse(
            engine, "Rep: Hello?\nProspect: We\u2019re struggling with reporting.\n"
        )
        assert "\u2019" in analysis.signals[0].evidence[0].quote


# -- Signals and objections ----------------------------------------------


def signals_in(said: str) -> set[SignalType]:
    transcript = infer_roles(parse_transcript(f"Rep: And you?\nProspect: {said}\n"))
    return {s.type for s in detect_signals(transcript)}


def objections_in(said: str) -> set[ObjectionCategory]:
    transcript = infer_roles(parse_transcript(f"Rep: And you?\nProspect: {said}\n"))
    return {o.category for o in detect_objections(transcript)}


class TestSignals:
    def test_detects_core_qualification_signals(self, qualified_transcript):
        found = {s.type for s in detect_signals(qualified_transcript)}
        assert {SignalType.BUDGET, SignalType.NEED, SignalType.NEXT_STEP} <= found

    def test_negated_signals_are_suppressed(self):
        """'not entirely my decision' must not count as authority."""
        transcript = infer_roles(parse_transcript(
            "Rep: Are you able to sign this off?\n"
            "Prospect: It's not entirely my decision, I need approval.\n"
        ))
        signals = {s.type: s for s in detect_signals(transcript)}
        authority = signals.get(SignalType.AUTHORITY)
        assert authority is None or authority.strength < 0.6

    @pytest.mark.parametrize(
        ("said", "signal"),
        [
            ("No, I'm the decision maker.", SignalType.AUTHORITY),
            ("no I'm the decision maker", SignalType.AUTHORITY),
            ("No... my decision.", SignalType.AUTHORITY),
            ("Oh, no - my decision.", SignalType.AUTHORITY),
            ("No problem. We have budget approved.", SignalType.BUDGET),
            ("No problem, we have budget approved.", SignalType.BUDGET),
            ("no worries budget approved", SignalType.BUDGET),
            ("Not really. Budget approved last week.", SignalType.BUDGET),
            ("We can't wait; we have budget.", SignalType.BUDGET),
        ],
    )
    def test_negation_ends_with_the_statement(self, said, signal):
        assert signal in signals_in(said)

    @pytest.mark.parametrize(
        ("said", "signal"),
        [
            ("We haven't got budget approved.", SignalType.BUDGET),
            ("We hadn't budget approved.", SignalType.BUDGET),
            ("It hasn't got budget approved.", SignalType.BUDGET),
            ("We have no IT budget approved.", SignalType.BUDGET),
            ("There is no, um, budget approved.", SignalType.BUDGET),
            ("We don't... have budget approved.", SignalType.BUDGET),
            ("It's not, you know, my decision.", SignalType.AUTHORITY),
            ("It's not, I think, my decision.", SignalType.AUTHORITY),
            ("No, it's not my decision.", SignalType.AUTHORITY),
            ("Not Q3.5 budget approved.", SignalType.BUDGET),
        ],
    )
    def test_negation_holds_within_a_statement(self, said, signal):
        assert signal not in signals_in(said)

    def test_prospect_statements_outweigh_rep_statements(self):
        """The same phrase means more from the buyer than from the seller."""
        prospect_says = infer_roles(parse_transcript(
            "Rep: How are things?\nProspect: We have budget for this.\n"
            "Rep: Good to hear.\nProspect: Yes we do.\n"
        ))
        rep_says = infer_roles(parse_transcript(
            "Rep: Most clients tell me we have budget for this.\n"
            "Prospect: Mm.\nRep: Anyway.\nProspect: Right.\n"
        ))
        p = {s.type: s.strength for s in detect_signals(prospect_says)}
        r = {s.type: s.strength for s in detect_signals(rep_says)}
        assert p.get(SignalType.BUDGET, 0) > r.get(SignalType.BUDGET, 0)

    def test_every_signal_carries_evidence(self, qualified_transcript):
        for signal in detect_signals(qualified_transcript):
            assert signal.evidence, f"{signal.type} has no evidence"
            assert signal.evidence[0].quote


class TestObjections:
    @pytest.mark.parametrize(
        "said",
        [
            "Honestly it's not too expensive for us.",
            "It isn't too expensive.",
            "I don't think it's too expensive.",
            "We have no security concerns at all.",
            "We don't already have a tool.",
        ],
    )
    def test_a_denied_objection_is_not_an_objection(self, said):
        assert objections_in(said) == set()

    @pytest.mark.parametrize(
        ("said", "category"),
        [
            ("No, it's too expensive.", ObjectionCategory.PRICE),
            ("no it's too expensive", ObjectionCategory.PRICE),
            ("no it is too expensive", ObjectionCategory.PRICE),
            ("I don't know, it's too expensive.", ObjectionCategory.PRICE),
            ("not really it's too expensive", ObjectionCategory.PRICE),
            ("Not for us, too expensive.", ObjectionCategory.PRICE),
            ("Why not? Too expensive.", ObjectionCategory.PRICE),
            ("We don't have the bandwidth.", ObjectionCategory.TIMING),
            ("I can't until I run it by legal.", ObjectionCategory.AUTHORITY),
        ],
    )
    def test_a_nearby_negator_does_not_hide_an_objection(self, said, category):
        assert category in objections_in(said)

    def test_detects_price_objection(self):
        transcript = infer_roles(parse_transcript(OBJECTION_CALL))
        categories = {o.category for o in detect_objections(transcript)}
        assert ObjectionCategory.PRICE in categories

    def test_addressed_flag_set_when_rep_responds(self):
        transcript = infer_roles(parse_transcript(OBJECTION_CALL))
        price = next(
            o for o in detect_objections(transcript)
            if o.category is ObjectionCategory.PRICE
        )
        assert price.addressed is True

    def test_unaddressed_when_rep_stays_silent(self):
        transcript = infer_roles(parse_transcript(
            "Rep: So that's the platform.\n"
            "Prospect: It's too expensive, that's out of our budget.\n"
            "Rep: Ok.\n"
        ))
        price = next(
            o for o in detect_objections(transcript)
            if o.category is ObjectionCategory.PRICE
        )
        assert price.addressed is False

    def test_objections_carry_playbook_guidance(self):
        transcript = infer_roles(parse_transcript(OBJECTION_CALL))
        for objection in detect_objections(transcript):
            assert len(objection.suggested_response) > 40


# -- Scoring --------------------------------------------------------------


class TestScoring:
    def test_weights_sum_to_one_hundred(self):
        """The score must be interpretable as 'out of 100'."""
        assert sum(WEIGHTS.values()) == pytest.approx(100.0)

    def test_qualified_call_outranks_rejection(self, engine):
        good = analyse(engine, QUALIFIED_CALL)
        bad = analyse(engine, REJECTION_CALL)
        assert good.lead_score.score > bad.lead_score.score
        assert good.lead_score.band is LeadBand.HOT
        assert bad.lead_score.band is LeadBand.DISQUALIFIED

    def test_rejection_is_disqualified_regardless_of_arithmetic(self, engine):
        analysis = analyse(engine, REJECTION_CALL)
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_score_is_bounded(self, engine):
        for text in (QUALIFIED_CALL, REJECTION_CALL, OBJECTION_CALL, SHORT_CALL):
            score = analyse(engine, text).lead_score.score
            assert 0.0 <= score <= 100.0

    def test_components_reconcile_with_the_total(self, engine):
        """The published arithmetic must actually produce the number."""
        score = analyse(engine, QUALIFIED_CALL).lead_score
        positive = sum(c.contribution for c in score.components)
        penalty = min(35.0, sum(-p.contribution for p in score.penalties))
        assert score.score == pytest.approx(max(0.0, positive - penalty), abs=0.15)

    def test_every_component_is_reported(self, engine):
        names = {c.name for c in analyse(engine, QUALIFIED_CALL).lead_score.components}
        assert names == set(WEIGHTS)

    def test_missing_next_step_is_flagged_as_risk(self, engine):
        analysis = analyse(engine, (
            "Rep: Tell me about your setup.\n"
            "Prospect: We're struggling with a manual process, it costs us a lot.\n"
            "Rep: Understood.\n"
            "Prospect: Anyway, I have to run.\n"
        ))
        assert RiskFlag.NO_NEXT_STEP in analysis.lead_score.risks

    def test_short_call_reports_low_confidence(self, engine):
        assert analyse(engine, SHORT_CALL).lead_score.confidence < 0.45

    def test_rationale_is_populated(self, engine):
        assert analyse(engine, QUALIFIED_CALL).lead_score.rationale


# -- Outcome, actions and summary ----------------------------------------


class TestBandBoundaries:
    @pytest.mark.parametrize("score, band", [
        (72.0, LeadBand.HOT), (71.9, LeadBand.WARM),
        (48.0, LeadBand.WARM), (47.9, LeadBand.COLD),
    ])
    def test_a_band_starts_exactly_at_its_threshold(self, score, band):
        assert scoring._band(score) is band


class TestOutcome:
    @pytest.mark.parametrize("day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    def test_proposed_weekdays_have_consistent_outcomes(self, engine, day):
        analysis = analyse(engine, f"Rep: Does {day} work for a demo?\nProspect: Yes.\n")
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED

    def test_the_rep_cannot_accept_a_slot_for_the_prospect(self, engine):
        analysis = analyse(engine, (
            "Rep: Let's do Tuesday.\n"
            "Prospect: What does it cost per seat?\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.NO_CLEAR_OUTCOME

    @pytest.mark.parametrize("reply", [
        "Let's do Tuesday?",
        "I won't see you Tuesday.",
        "Wednesday at 3 is not good.",
        "Wednesday at 3 is good?",
        "Don't put me down for Friday.",
    ])
    def test_declining_or_questioning_a_slot_is_not_a_booking(self, engine, reply):
        analysis = analyse(engine, f"Rep: Any preference?\nProspect: {reply}\n")
        assert analysis.outcome.label is not CallOutcomeLabel.MEETING_BOOKED

    @pytest.mark.parametrize("text,expected", [
        (QUALIFIED_CALL, CallOutcomeLabel.MEETING_BOOKED),
        (REJECTION_CALL, CallOutcomeLabel.NOT_INTERESTED),
    ])
    def test_classifies_outcomes(self, engine, text, expected):
        assert analyse(engine, text).outcome.label is expected

    def test_rejection_beats_a_positive_phrase(self, engine):
        """Precedence: a refusal outranks a politeness elsewhere in the call."""
        analysis = analyse(engine, (
            "Rep: Could we schedule a demo next week?\n"
            "Prospect: That sounds good in principle, but I'm not interested. "
            "Please take me off your list.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.NOT_INTERESTED

    @pytest.mark.parametrize("closing", [
        "Prospect: Tuesday works.\nRep: Anything else?\nProspect: No, thank you.\n",
        "Prospect: Tuesday works. No, thank you, that's all.\n",
    ])
    def test_a_polite_no_after_booking_is_not_a_rejection(self, engine, closing):
        analysis = analyse(engine, "Rep: Shall we say Tuesday?\n" + closing)
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("call", [
        "Rep: Could I show you a demo?\nProspect: No, thank you.\n",
        # Somebody else's booking, and a booking that is no longer the last word.
        "Prospect A: Tuesday works.\nRep: And for you?\nProspect B: No, thank you.\n",
        "Prospect: Tuesday works.\nRep: Great.\nProspect: Actually, hold on.\n"
        "Rep: Shall I still book it?\nProspect: No, thank you.\n",
        "Prospect: Tuesday works.\nRep: Anything else?\n"
        "Prospect: No, thank you. We're not interested after all.\n",
        "Prospect: I don't think Tuesday works.\nRep: Anything else?\n"
        "Prospect: No, thank you.\n",
    ])
    def test_no_thank_you_is_otherwise_still_a_rejection(self, engine, call):
        analysis = analyse(engine, "Rep: Thanks for the time.\n" + call)
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_no_signal_yields_no_clear_outcome(self, engine):
        analysis = analyse(engine, (
            "Rep: The weather has been strange this week.\n"
            "Prospect: It really has been unusual lately.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.NO_CLEAR_OUTCOME


class TestRejectionTargeting:
    """A rejection phrase aimed at a date is not a rejection of the offering.

    Found by a real transcript: "the other vendor wanted six weeks for a POC,
    which doesn't fit February at all" was classified NOT_A_FIT. Because a
    rejection hard-overrides the band, a call with approved budget, a named
    deadline and a booked next step came out DISQUALIFIED -- from a sentence
    complaining that a *competitor* was too slow.
    """

    @pytest.mark.parametrize("words", [
        "Please stop calling me every week.",
        "Take me off the Friday list.",
        "Please remove me from Friday's list.",
    ])
    def test_an_opt_out_that_names_a_day_is_still_an_opt_out(self, engine, words):
        result = analyse(engine, f"Rep: Hi, Sam from Acme.\nProspect: {words}\nRep: Okay.")
        assert result.outcome.label is CallOutcomeLabel.NOT_INTERESTED
        assert result.lead_score.band is LeadBand.DISQUALIFIED

    def test_ruling_out_a_day_is_not_an_opt_out(self, engine):
        result = analyse(
            engine, "Rep: Hi, Sam from Acme.\nProspect: Don't call on Monday, I'm away."
        )
        assert result.lead_score.band is not LeadBand.DISQUALIFIED

    def test_a_schedule_complaint_is_not_a_rejection(self, engine):
        analysis = analyse(engine, (
            "Rep: What would you need to see to move forward?\n"
            "Prospect: A proof of concept. The other vendor wanted six weeks, "
            "which doesn't fit February at all.\n"
            "Rep: We can do it in a week. Shall we start Tuesday?\n"
            "Prospect: Tuesday works, send the invite.\n"
        ))
        assert analysis.outcome.label is not CallOutcomeLabel.NOT_A_FIT
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("object_phrase", [
        "February", "our timeline", "the deadline", "that quarter", "Q1",
    ])
    def test_schedule_objects_are_recognised(self, engine, object_phrase):
        analysis = analyse(engine, (
            "Rep: How does the timing look on your side?\n"
            f"Prospect: Their plan doesn't fit {object_phrase}, so we need "
            "something quicker.\n"
        ))
        assert analysis.outcome.label is not CallOutcomeLabel.NOT_A_FIT

    @pytest.mark.parametrize("line", [
        "We're not interested. Don't schedule a demo.",
        "We're not interested, don't schedule a demo.",
        "This is not a fit. Next week I'm away anyway.",
    ])
    def test_a_date_in_the_next_statement_does_not_excuse_a_rejection(self, engine, line):
        analysis = analyse(engine, f"Rep: Shall we set up a demo?\nProspect: {line}\n")
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_a_genuine_fit_rejection_still_fires(self):
        """The guard must not swallow the case it was carved out of."""
        engine = AnalysisEngine()
        for text in (
            "Prospect: Honestly this is not a fit for us at all.",
            "Prospect: It doesn't fit what we need, sorry.",
            "Prospect: You're too small for us, we need an enterprise vendor.",
        ):
            analysis = analyse(engine, f"Rep: Thanks for the time.\n{text}\n")
            assert analysis.outcome.label is CallOutcomeLabel.NOT_A_FIT, text

    def test_the_shipped_rejection_example_is_still_disqualified(self, engine):
        """Guard against over-correcting into a system that never rejects."""
        analysis = analyse(engine, REJECTION_CALL)
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED


class TestRejectionsExchangedWithAnotherVendor:
    """Issue #40, the detection half: "they said we're not a fit" is not "we're
    not a fit for you".

    A guard that swallows a genuine rejection costs more than one that lets a
    false one through, so the second list matters more than the first: every
    entry has a third party in it and still rejects the caller.
    """

    @staticmethod
    def band(engine, line: str) -> LeadBand:
        text = f"Rep: Thanks for taking the call.\nProspect: {line}\n"
        return analyse(engine, text).lead_score.band

    @pytest.mark.parametrize("line", [
        "The other vendor said we're not a fit for them.",
        "The other vendor said we're not a fit for them, which is why I'm talking to you.",
        "The other vendor said we're not a fit for them so I called you.",
        "The other vendor said we're not a fit, and that's why I'm calling you.",
        "Our current provider told us that we were not a fit for their new plan.",
        "Two suppliers have already told us we're just not a fit.",
        "We told the incumbent we're not interested in renewing.",
        "I told our current provider we're not interested in a renewal.",
        "We told the other vendor that we're not interested in their offer.",
        "We told the other vendor they're not a fit for us.",
    ])
    def test_a_rejection_between_the_prospect_and_a_vendor_is_not_ours(
        self, engine, line
    ):
        assert self.band(engine, line) is not LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("line", [
        "My boss said we're not interested.",
        "We told them we're not interested in your product.",
        "I told your colleague we're not interested.",
        "The team decided it's not a fit.",
        "Our current vendor is fine, we're not interested.",
        "Our current vendor is fine we're not interested.",
        "The other vendor is cheaper so you're not a fit.",
        # Agreeing with, or repeating, what was said to a vendor.
        "Like I told the other vendor, we're not interested.",
        "Like I told the other vendor we're not interested in their stuff.",
        "I already told the other vendor. We're not interested.",
        "We tell every vendor we're not interested in their pitch.",
        "I already told the vendor we're not interested in their tool.",
        # The vendor is speaking about the caller, or advising the prospect.
        "Our current vendor said you're not a fit.",
        "Our IT provider said it's not a fit.",
        "Our vendor management team said we're not a fit.",
        "Our provider already said we're not interested.",
        "The other vendor said we're not a fit for this kind of tool.",
        # What was refused is leaving the vendor, not staying with it.
        "We told the incumbent we're not interested in switching.",
        "We told the incumbent we're not interested in looking at alternatives.",
        "We told the other vendor we're not interested, we're happy as we are.",
        # The rejection is extended to the caller.
        "We told the incumbent we're not interested in renewing, and the same goes for you.",
        "We told the incumbent we're not interested in renewing. Same goes for you.",
        "We told the incumbent we're not interested in renewing. Goes for you as well.",
        "We told the other vendor we're not interested in their tool or yours.",
        "We told the other vendor we're not interested in their tool or anyone else's.",
    ])
    def test_a_third_party_in_the_sentence_does_not_excuse_a_rejection(
        self, engine, line
    ):
        assert self.band(engine, line) is LeadBand.DISQUALIFIED


class TestNextActions:
    def test_rejection_produces_a_closing_action_only(self, engine):
        actions = analyse(engine, REJECTION_CALL).next_actions
        assert len(actions) == 1
        assert "closed-lost" in actions[0].action

    def test_booked_meeting_produces_a_p0_confirmation(self, engine):
        actions = analyse(engine, QUALIFIED_CALL).next_actions
        assert actions[0].priority.value == "p0"
        assert "invite" in actions[0].action.lower()

    def test_actions_are_always_produced(self, engine):
        for text in (QUALIFIED_CALL, REJECTION_CALL, OBJECTION_CALL, SHORT_CALL):
            assert analyse(engine, text).next_actions


class TestTalkMetrics:
    def test_ratios_sum_to_one(self, engine):
        talk = analyse(engine, QUALIFIED_CALL).talk_metrics
        assert talk.rep_talk_ratio + talk.prospect_talk_ratio == pytest.approx(1.0)

    def test_counts_rep_questions(self, engine):
        assert analyse(engine, QUALIFIED_CALL).talk_metrics.question_count_rep >= 1


class TestSummary:
    def test_quotes_are_verbatim_from_the_transcript(self, engine):
        """Extractive, never generative — a hallucinated quote is unusable."""
        transcript, analysis = engine.analyse_text(QUALIFIED_CALL, call_id="t")
        haystack = " ".join(s.text for s in transcript.segments).lower()
        for quote in analysis.summary.key_quotes:
            assert quote.quote.rstrip("…").lower()[:60] in haystack

    def test_topics_exclude_filler_words(self, engine):
        topics = analyse(engine, QUALIFIED_CALL).topics
        assert not ({"thats", "ill", "yeah", "the"} & set(topics))


# -- Engine contract ------------------------------------------------------


class TestEngineContract:
    def test_analysis_is_deterministic(self, engine):
        """Same input, same output — a drifting score cannot be debugged."""
        def normalise(analysis):
            payload = analysis.model_dump(mode="json")
            payload.pop("analyzed_at")
            payload["metadata"].pop("processing_ms")
            return json.dumps(payload, sort_keys=True)

        transcript, _ = engine.analyse_text(QUALIFIED_CALL, call_id="t")
        results = {normalise(engine.analyse(transcript, "t")) for _ in range(3)}
        assert len(results) == 1

    def test_analyse_text_returns_roles_attached(self, engine):
        """The returned transcript must match the one the analysis used."""
        transcript, _ = engine.analyse_text(QUALIFIED_CALL, call_id="t")
        assert any(s.role is not SpeakerRole.UNKNOWN for s in transcript.segments)

    def test_undiarised_input_produces_a_warning(self, engine):
        analysis = analyse(engine, "We discussed pricing and it went reasonably well.")
        assert any("role" in w.lower() for w in analysis.metadata.warnings)

    def test_metadata_records_the_analyzers_used(self, engine):
        metadata = analyse(engine, QUALIFIED_CALL).metadata
        assert metadata.engine_version
        assert metadata.analyzers["sentiment"] == "lexicon-v1"


class TestLexiconHygiene:
    def test_no_phrase_appears_in_two_signal_types(self):
        """A duplicated phrase makes strengths depend on dict ordering."""
        seen: dict[str, str] = {}
        duplicates = []
        for signal_type, entries in lexicons.SIGNAL_PHRASES.items():
            for phrase, _ in entries:
                if phrase in seen:
                    duplicates.append((phrase, seen[phrase], signal_type.value))
                seen[phrase] = signal_type.value
        assert not duplicates, f"duplicate signal phrases: {duplicates}"

    def test_weights_are_in_range(self):
        for entries in lexicons.SIGNAL_PHRASES.values():
            for phrase, weight in entries:
                assert 0.0 < weight <= 1.0, phrase

    def test_slot_agreements_are_meeting_phrases(self):
        """They are found through the outcome lexicon, so an entry missing from
        it would silently never match."""
        booked = {phrase for phrase, _ in lexicons.OUTCOME_PHRASES["meeting_booked"]}
        assert booked >= lexicons.SLOT_AGREEMENT_PHRASES

    def test_every_objection_category_has_a_playbook(self):
        assert set(lexicons.OBJECTION_PHRASES) <= set(lexicons.OBJECTION_PLAYBOOK)


class TestScoringUsesTimingsWhenAvailable:
    """Talk balance drives two scored terms. When the transcript is timed,
    both must measure seconds rather than word share.

    Word share is a biased proxy: two speakers at different speech rates
    produce different word counts for the same airtime. Published samples
    separate won from lost calls by roughly five points of *time* share, a
    margin the proxy can easily swallow.
    """

    TIMED_PROSPECT_HEAVY = (
        "WEBVTT\n\n"
        "1\n00:00:00.000 --> 00:00:20.000\nRep: So. Tell me. Everything.\n\n"
        "2\n00:00:20.000 --> 00:00:25.000\nProspect: We have eighty pipelines "
        "and two engineers babysitting them every week, which is exactly why "
        "we have budget approved to fix it now.\n"
    )

    def test_engagement_detail_names_its_basis(self, engine):
        """A reader must be able to tell which quantity produced the number."""
        timed = analyse(engine, self.TIMED_PROSPECT_HEAVY)
        engagement = next(
            c for c in timed.lead_score.components if c.name == "engagement"
        )
        assert "talk time" in engagement.detail

        untimed = analyse(engine, QUALIFIED_CALL)
        engagement = next(
            c for c in untimed.lead_score.components if c.name == "engagement"
        )
        assert "words" in engagement.detail

    def test_the_two_bases_disagree_on_this_transcript(self, engine):
        """If they always agreed the change would be pointless. Here the rep
        holds 80% of the airtime while speaking a fifth of the words."""
        analysis = analyse(engine, self.TIMED_PROSPECT_HEAVY)
        assert analysis.dynamics.rep_talk_time_ratio is not None
        assert analysis.dynamics.rep_talk_time_ratio > 0.75
        assert analysis.talk_metrics.rep_talk_ratio < 0.25

    def test_monologue_risk_uses_seconds_when_timed(self, engine):
        """160 words is under the 400-word fallback, but spoken over four
        minutes it is exactly the monologue the flag exists to catch."""
        slow = (
            "WEBVTT\n\n"
            "1\n00:00:00.000 --> 00:04:00.000\nRep: "
            + " ".join(["so"] * 160)
            + "\n\n2\n00:04:00.000 --> 00:04:20.000\nProspect: Right, I see, "
            "that is interesting, tell me about the pricing please.\n"
        )
        analysis = analyse(engine, slow)
        assert analysis.talk_metrics.longest_rep_monologue_words < 400
        assert RiskFlag.REP_MONOLOGUE in analysis.lead_score.risks

    def test_untimed_scores_are_unchanged_by_the_new_code_path(self, engine):
        """Plain text is most of what this product sees; it must be unaffected."""
        analysis = analyse(engine, QUALIFIED_CALL)
        assert analysis.dynamics.available is False
        assert analysis.lead_score.band is LeadBand.HOT


class TestDynamicsReachTheAnalysis:
    def test_analysis_carries_a_dynamics_block(self, engine):
        analysis = analyse(engine, QUALIFIED_CALL)
        assert analysis.dynamics is not None
        assert analysis.dynamics.available is False

    def test_the_dynamics_analyzer_is_named_in_metadata(self, engine):
        """Every analyzer that contributed must be identifiable after the fact."""
        analysis = analyse(engine, QUALIFIED_CALL)
        assert analysis.metadata.analyzers["dynamics"] == "timings-v1"

    def test_engine_version_moved_with_the_scoring_change(self):
        """Scores for timed transcripts changed, so stored results must be
        distinguishable from ones produced by the previous engine."""
        from app.domain.models import ENGINE_VERSION

        assert ENGINE_VERSION != "1.0.0"


class TestSupersededRejection:
    """Issue #40: a rejection the prospect later reverses is not a rejection.

    Rejections outrank every positive outcome and hard-override the band, so a
    single matched phrase decided the call regardless of anything after it.
    "The other vendor said we're not a fit for them, which is why I'm talking
    to you" disqualified a call scoring 72.4 -- above the hot threshold --
    in which the prospect went on to book a demo.

    The rule is that the prospect's final word wins, and only a concrete
    commitment counts as one. Each guard below exists because a looser rule
    would let a real rejection through.
    """

    STRONG_TAIL = (
        "Prospect: Honestly our process is a mess and it costs us two days a week.\n"
        "Prospect: We have budget allocated this quarter and I can approve it.\n"
        "Rep: Shall we book a demo for Tuesday?\n"
        "Prospect: Tuesday works, send the invite.\n"
    )

    def test_a_later_prospect_booking_supersedes_a_third_party_rejection(self, engine):
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: The other vendor said we're not a fit for them, which is "
            "why I'm talking to you.\n" + self.STRONG_TAIL
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    def test_rejecting_the_incumbent_then_booking_is_not_a_rejection(self, engine):
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: We told the incumbent we're not interested in renewing.\n"
            + self.STRONG_TAIL
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    def test_the_overridden_rejection_is_surfaced_for_review(self, engine):
        """Overriding a rejection is a judgement call; a human should be able
        to see that it was made and on which words."""
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: Honestly, we're not interested.\n" + self.STRONG_TAIL
        ))
        superseded = analysis.outcome.superseded_rejection
        assert superseded is not None
        assert superseded.matched_phrase == "not interested"
        assert any("not interested" in w for w in analysis.metadata.warnings)

    # -- Guards: each of these must stay a rejection. ------------------------

    def test_a_rejection_after_a_booking_still_disqualifies(self, engine):
        """Order matters: booking then rejecting is a cancelled deal."""
        analysis = analyse(engine, (
            "Rep: Shall we book a demo?\n"
            "Prospect: Sure, does Tuesday work?\n"
            "Rep: Tuesday's great.\n"
            "Prospect: Actually we're not interested, please take me off your list.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_polite_agreement_after_a_rejection_does_not_supersede_it(self, engine):
        """'That works' is in the meeting-booked lexicon, but agreeing to be
        removed from a list is not booking a meeting."""
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: Honestly we're not interested.\n"
            "Rep: Understood, I'll take you off our list.\n"
            "Prospect: That works, thanks.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_a_rep_side_booking_does_not_supersede_a_prospect_rejection(self, engine):
        """The rep cannot book a meeting on the prospect's behalf."""
        analysis = analyse(engine, (
            "Prospect: We're not interested, no thank you.\n"
            "Rep: I'll send an invite for Tuesday anyway, in case.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_a_brush_off_is_not_a_booking(self, engine):
        """'Send me something' is a NEXT_STEP signal and the classic brush-off,
        which is why supersession keys on concrete bookings, not next steps."""
        analysis = analyse(engine, (
            "Rep: Do you have two minutes?\n"
            "Prospect: Just send me something by email.\n"
            "Prospect: Honestly, we're not interested. No thank you.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert analysis.outcome.superseded_rejection is None

    def test_without_speaker_roles_rejection_precedence_is_unchanged(self, engine):
        """No roles means no way to know who booked, so stay conservative."""
        analysis = analyse(engine, (
            "We're not a fit for that other vendor's plan.\n"
            "Tuesday works, send the invite.\n"
        ))
        assert analysis.outcome.superseded_rejection is None

    OPENING = (
        "Rep: Hi, how do you handle pipelines today?\n"
        "Prospect: We're struggling with it. We have budget approved, I'm the "
        "decision maker and need this by March.\n"
    )

    @pytest.mark.parametrize("closing", [
        "Prospect: Tuesday works.",
        "Prospect: Okay, fine. Next Tuesday works for me.",
        "Prospect: No problem, Thursday works.",
        "Prospect: Not Monday, but Friday works.",
        "Prospect: I think Wednesday works, what time?",
        "Prospect: OK, let's do Tuesday.",
        "Prospect: Alright, see you Tuesday.",
        "Prospect: Sure, Wednesday at 3 is good.",
        "Prospect: Put me down for Friday.",
    ])
    def test_naming_a_day_supersedes_the_same_prospects_rejection(self, engine, closing):
        analysis = analyse(engine, (
            self.OPENING + "Prospect: We're not interested.\n"
            "Rep: Could I show you one thing?\n" + closing + "\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.outcome.superseded_rejection is not None
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("closing", [
        # Refused, doubted, conditional or asked, but not agreed.
        "Prospect: I don't think Tuesday works, no.",
        "Prospect: Neither Thursday nor Friday works.",
        "Prospect: I'm really not at all sure that next Tuesday works.",
        "Prospect: I doubt Tuesday works.",
        "Prospect: I'll have to see if Tuesday works.",
        "Prospect: Tuesday works? I don't think so.",
        "Prospect: Tuesday works for nobody here.",
        "Prospect: Does Tuesday work?",
        "Prospect: Don't call me Tuesday.",
        "Prospect: We did Tuesday already.",
        "Prospect: Is Tuesday good?",
        "Prospect: Let's not do Tuesday.",
        "Prospect: Let's do Tuesday, shall we?",
        "Prospect: Let's do Tuesday or Thursday.",
        "Prospect: See you. Tuesday?",
        "Prospect: I won't see you Tuesday.",
        "Prospect: Wednesday at 3 is good?",
        "Prospect: Don't put me down for Friday.",
        "Prospect: Do not put it in the calendar.",
        "Prospect: Please don't send me another calendar invite.",
        # Agreed, but with someone else.
        "Prospect: We're about to schedule a demo with Gong.",
        "Prospect: I told Gong Tuesday works.",
        "Prospect: Tuesday works for a demo with Gong.",
        "Prospect: They'll see you on the other side.",
    ])
    def test_anything_short_of_agreeing_a_day_keeps_the_rejection(self, engine, closing):
        analysis = analyse(engine, (
            self.OPENING + "Prospect: We're not interested.\n"
            "Rep: Would Tuesday help?\n" + closing + "\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert analysis.outcome.superseded_rejection is None

    @pytest.mark.parametrize("phrase", sorted(lexicons.SLOT_AGREEMENT_PHRASES))
    def test_each_slot_agreement_is_cited_when_it_reverses_a_refusal(self, engine, phrase):
        analysis = analyse(engine, (
            "Rep: Do you have a moment?\n"
            "Prospect: We're not interested.\n"
            f"Prospect: {phrase}.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED
        assert analysis.outcome.evidence[0].matched_phrase == phrase

    @pytest.mark.parametrize("opt_out", [
        "Actually we're not interested, please take me off your list and don't "
        "send me a calendar invite.",
        "Please remove me from your list.",
        "Stop calling.",
        "Don't call again.",
        "We're not interested. Take us off your list.",
        "Not interested. Please do not contact us.",
        "Not interested. Please don\u2019t call again.",
    ])
    def test_an_opt_out_is_never_superseded(self, engine, opt_out):
        """Contacting someone who opted out costs far more than a missed
        meeting, and "Tuesday works" may be the date of the removal."""
        analysis = analyse(engine, (
            self.OPENING + f"Prospect: {opt_out}\n"
            "Rep: I can have that done by Tuesday.\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert analysis.outcome.superseded_rejection is None

    def test_taking_it_back_in_the_same_breath_counts(self, engine):
        analysis = analyse(engine, (
            self.OPENING + "Prospect: We're not interested. Hold on, though. Tuesday works.\n"
        ))
        assert analysis.outcome.superseded_rejection is not None

    def test_the_plainest_refusal_is_the_one_quoted(self, engine):
        analysis = analyse(engine, (
            self.OPENING + "Prospect: No, thank you.\nRep: May I ask why?\n"
            "Prospect: We're not interested.\nRep: One quick look?\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.outcome.superseded_rejection.matched_phrase == "not interested"

    def test_a_reversal_does_not_speak_for_the_prospect_who_still_refuses(self, engine):
        analysis = analyse(engine, (
            "Rep: Thanks both for joining.\n"
            "Prospect A: We're not interested.\n"
            "Prospect B: I'm not interested either.\n"
            "Rep: Could I show you one thing?\n"
            "Prospect A: Fine, Tuesday works.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_a_rep_confirming_the_opt_out_also_blocks_it(self, engine):
        analysis = analyse(engine, (
            self.OPENING + "Prospect: We're not interested.\n"
            "Rep: Understood, I'll take you off our list by Tuesday.\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("rejection", [
        "We're not interested. Take me off your list.",
        "We're not interested.",
    ])
    def test_one_prospect_cannot_reverse_anothers_rejection(self, engine, rejection):
        analysis = analyse(engine, (
            "Rep: Thanks both for joining.\n"
            f"Prospect A: Honestly, {rejection}\n"
            "Prospect B: Tuesday works for me though.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert analysis.outcome.superseded_rejection is None

    def test_a_rejection_by_an_unidentified_speaker_stands(self, engine):
        """Nobody knows whose rejection it was, so nobody can be said to have
        taken it back, and the warning must not call them the prospect."""
        analysis = analyse(engine, (
            "Rep: Thanks both for joining.\n"
            "Morgan: We're not interested.\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert not any("The prospect said" in w for w in analysis.metadata.warnings)

    @pytest.mark.parametrize("line", [
        "Honestly, you're not a fit for our enterprise plan.",
        "Looking at your numbers, you're just not a fit for us.",
        "I'll be straight with you, we're not a fit for what you need.",
        "I'm afraid your team is not a fit for the platform.",
        "A ten seat deal is too small for us.",
        "Unfortunately your use case doesn't fit our platform.",
        "I have to tell you that I think you're not a fit for our plan.",
        "You're not a fit for our enterprise plan. Does that make sense?",
    ])
    def test_a_prospect_cannot_reverse_the_seller_declining(self, engine, line):
        analysis = analyse(engine, (
            f"Prospect: We'd like to see it.\nRep: {line}\nProspect: Tuesday works.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.NOT_A_FIT
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        assert analysis.outcome.superseded_rejection is None

    @pytest.mark.parametrize("line", [
        "I know you said you're not interested, but could I show you one thing?",
        "So you're not interested?",
        "I hear that you're not interested right now.",
        "You said we're not a fit, and I'd like to change your mind.",
        "So we're not a fit?",
        "I get that we're not a fit today.",
        "Your colleagues think we're not a fit.",
        "Plenty of customers were not a fit at first.",
        "Okay, so it's not a fit right now.",
        "If you're under fifty seats, you're not a fit for our enterprise plan.",
        "That doesn't mean you're not a fit for our enterprise plan.",
        "Last year you were not a fit, but we have changed the plans.",
        "That slot doesn't fit my calendar, how about Tuesday?",
        "Sorry, have I got the wrong department?",
    ])
    def test_a_rep_relaying_the_rejection_does_not_make_it_final(self, engine, line):
        """These are the prospect's position, a condition or not a verdict at
        all, so the prospect agreeing a day still takes them back."""
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\nProspect: We're not interested.\n"
            f"Rep: {line}\nProspect: Okay, Tuesday works.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED

    def test_the_warning_attributes_the_quote_to_whoever_said_it(self, engine):
        analysis = analyse(engine, (
            "Rep: I know you said you're not interested, but could I show you?\n"
            "Prospect: Okay, Tuesday works.\n"
        ))
        assert analysis.outcome.superseded_rejection.role is SpeakerRole.REP
        warning = next(w for w in analysis.metadata.warnings if "not interested" in w)
        assert warning.startswith('The rep said "not interested"')

    def test_the_warning_names_the_outcome_the_call_actually_got(self, engine):
        """A gatekeeper outranks a booking, so "scored on the meeting" was untrue
        for a call that ended up as gatekeeper_only."""
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: We're not interested. I'm not the right person anyway.\n"
            "Rep: Could you point me to them on Tuesday?\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.GATEKEEPER_ONLY
        warning = next(w for w in analysis.metadata.warnings if "not interested" in w)
        assert "gatekeeper only" in warning
        assert "scored on the meeting" not in warning
        assert any(e.matched_phrase == "tuesday works" for e in analysis.outcome.evidence)

    def test_the_most_serious_rejection_is_the_one_quoted(self, engine):
        """Quoting the last one let "no thank you" hide "not interested"."""
        analysis = analyse(engine, (
            "Rep: Thanks for taking the call.\n"
            "Prospect: We're not interested in this at all.\n"
            "Rep: Can I send you a brochure?\nProspect: No thank you.\n"
            "Rep: I know you said it's not a fit, but would ten minutes help?\n"
            "Prospect: Oh, go on. Tuesday works.\n"
        ))
        superseded = analysis.outcome.superseded_rejection
        assert superseded.matched_phrase == "not interested"
        assert superseded.role is SpeakerRole.PROSPECT

    def test_the_deciding_booking_is_always_in_the_evidence(self, engine):
        analysis = analyse(engine, (
            "Rep: I'd like to schedule a demo. I can send you an invite, a calendar "
            "invite, whatever suits.\nProspect: We're not interested.\n"
            "Rep: Shall I book it in anyway?\nProspect: Fine, Tuesday works.\n"
        ))
        evidence = analysis.outcome.evidence
        assert len(evidence) == 3
        assert evidence[-1].matched_phrase == "tuesday works"

    def test_a_seller_declining_is_not_reported_as_the_prospect_rejecting(self, engine):
        analysis = analyse(engine, (
            "Prospect: We'd like to see it.\n"
            "Rep: Honestly, you're not a fit for our enterprise plan.\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED
        said = [*analysis.lead_score.rationale, analysis.next_actions[0].rationale]
        assert not any("prospect" in line and "rejected" in line for line in said)


class TestObjectionsSettledByABooking:
    """A NEED or COMPETITOR objection at 0.85 or more disqualifies on its own,
    so a rejection the prospect took back still ended DISQUALIFIED when the same
    breath held an objection."""

    OBJECTION = "we don't see the value and we already have a tool."

    @pytest.mark.parametrize("opening", ["Honestly not interested, ", "Honestly, "])
    def test_a_later_booking_stops_it_from_disqualifying(self, engine, opening):
        """With or without a rejection phrase: the objection is what the
        prospect got past in both."""
        analysis = analyse(engine, (
            f"Rep: Thanks for the time.\nProspect: {opening}{self.OBJECTION}\n"
            "Rep: What if it paid for itself in a quarter?\n"
            "Prospect: Tuesday works.\n"
        ))
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.lead_score.band is not LeadBand.DISQUALIFIED
        # Still reported, and still paid for in points.
        categories = {o.category for o in analysis.objections}
        assert categories >= {ObjectionCategory.NEED, ObjectionCategory.COMPETITOR}
        assert RiskFlag.COMPETITOR_INCUMBENT in analysis.lead_score.risks

    @pytest.mark.parametrize("line", [
        "Prospect: Actually, we just signed with another vendor.",
        "Prospect A: Tuesday works. Although honestly, we don't see the value.",
    ])
    def test_an_objection_after_the_booking_still_disqualifies(self, engine, line):
        analysis = analyse(engine, (
            "Rep: Shall we say Tuesday?\nProspect: Tuesday works.\n"
            f"Rep: Great.\n{line}\n"
        ))
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    def test_a_late_objection_counts_even_when_earlier_ones_fill_the_evidence(
        self, engine
    ):
        """Reported evidence is the four strongest matches, so the objection
        raised after the booking can be missing from it."""
        analysis = analyse(engine, (
            "Rep: Thanks for the time.\n"
            + "Prospect: We just signed with another vendor.\n" * 4
            + "Rep: Would ten minutes help?\nProspect: Tuesday works.\n"
            "Prospect: Though really we're happy with our current vendor.\n"
        ))
        competitor = next(
            o for o in analysis.objections if o.category is ObjectionCategory.COMPETITOR
        )
        assert all("happy" not in e.quote for e in competitor.evidence)
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED

    @pytest.mark.parametrize("call", [
        # Another prospect's agreement does not settle this one's objection.
        "Prospect A: We don't see the value.\nProspect B: Tuesday works.\n",
        "Prospect: We don't see the value.\nProspect: I don't think Tuesday works.\n",
        "Prospect: We don't see the value. Take us off your list.\n"
        "Prospect: Tuesday works.\n",
        "Prospect: We don't see the value.\nRep: Tuesday works for me.\n",
    ])
    def test_what_cannot_reverse_a_rejection_cannot_settle_an_objection(
        self, engine, call
    ):
        analysis = analyse(engine, "Rep: Thanks for the time.\n" + call)
        assert analysis.lead_score.band is LeadBand.DISQUALIFIED


def _call(*lines: tuple[str, str], seconds: tuple[float, ...] | None = None) -> str:
    """A JSON transcript, back to back when ``seconds`` gives cue lengths."""
    segments: list[dict[str, object]] = []
    clock = 0.0
    for i, (speaker, text) in enumerate(lines):
        segment: dict[str, object] = {"speaker": speaker, "text": text}
        if seconds is not None:
            segment |= {"start": clock, "end": clock + seconds[i]}
            clock += seconds[i]
        segments.append(segment)
    return json.dumps({"segments": segments})


class TestMultiPartyCalls:
    """Issue #44: a call is not two-party because two speakers were picked.

    Ranking the top two speakers and dropping the rest turned a rep, a sales
    engineer and a buyer into a confident split between the first two.
    """

    REP = ("I'm calling from Northwind, does that make sense, and what are you "
           "running for your data pipelines today?")
    ENGINEER = ("Our platform watches the jobs and restarts them, let me walk you "
                "through how the scheduler handles a failure.")
    BUYER = ("We currently run eighty pipelines by hand, our team is two people, "
             "and we have budget approved to fix it.")

    def roles(self, content: str) -> dict[str, SpeakerRole]:
        transcript = infer_roles(parse_transcript(content))
        return {s.speaker: s.role for s in transcript.segments}

    def test_several_labelled_people_per_side(self, engine):
        content = _call(
            ("Rep", self.REP), ("Prospect", self.BUYER),
            ("Sales Engineer", self.ENGINEER), ("Customer 2", self.BUYER),
        )
        assert self.roles(content) == {
            "Rep": SpeakerRole.REP,
            "Sales Engineer": SpeakerRole.REP,
            "Prospect": SpeakerRole.PROSPECT,
            "Customer 2": SpeakerRole.PROSPECT,
        }
        talk = analyse(engine, content).talk_metrics
        assert talk.roles_uncertain is False
        assert talk.rep_talk_ratio + talk.prospect_talk_ratio == pytest.approx(1.0)

    THREE_UNLABELLED = (
        ("spk_0", REP), ("spk_2", BUYER), ("spk_1", ENGINEER),
        ("spk_0", REP), ("spk_2", BUYER), ("spk_1", ENGINEER),
    )

    def test_three_unlabelled_speakers_are_not_forced_into_two_sides(self):
        assert set(self.roles(_call(*self.THREE_UNLABELLED)).values()) == {
            SpeakerRole.UNKNOWN
        }

    @pytest.mark.parametrize("seconds", [None, (9.0, 8.0, 8.0, 9.0, 8.0, 8.0)])
    def test_three_unlabelled_speakers_report_no_talk_ratio(self, engine, seconds):
        analysis = analyse(engine, _call(*self.THREE_UNLABELLED, seconds=seconds))
        assert analysis.talk_metrics.roles_uncertain is True
        assert analysis.talk_metrics.rep_talk_ratio == 0.0
        assert analysis.talk_metrics.prospect_talk_ratio == 0.0
        assert analysis.dynamics.available is (seconds is not None)
        assert analysis.dynamics.rep_talk_time_ratio is None
        assert analysis.dynamics.prospect_share_by_third is None
        assert not any("Talk balance" in b for b in analysis.summary.bullets)
        engagement = next(
            c for c in analysis.lead_score.components if c.name == "engagement"
        )
        assert engagement.raw == 0.5

        warning = next(w for w in analysis.metadata.warnings if "side" in w)
        assert "100%" in warning
        assert "Sales Engineer" in warning  # shows how to label a third person

    @pytest.mark.parametrize("names", [("spk_0", "spk_1"), ("Rep", "Dana"),
                                       ("Rep", "Prospect")])
    @pytest.mark.parametrize("seconds", [None, (9.0, 8.0, 1.5, 9.0, 8.0)])
    def test_a_stray_line_leaves_a_two_party_result_alone(
        self, engine, names, seconds
    ):
        rep, buyer = names
        content = _call(
            (rep, self.REP), (buyer, self.BUYER), ("spk_9", "Sorry, wrong room."),
            (rep, self.REP), (buyer, self.BUYER), seconds=seconds,
        )
        assert self.roles(content) == {
            rep: SpeakerRole.REP,
            buyer: SpeakerRole.PROSPECT,
            "spk_9": SpeakerRole.UNKNOWN,
        }
        analysis = analyse(engine, content)
        assert analysis.talk_metrics.roles_uncertain is False
        assert 0.3 < analysis.talk_metrics.rep_talk_ratio < 0.7
        if seconds is not None:
            assert analysis.dynamics.rep_talk_time_ratio == pytest.approx(18 / 34, abs=1e-3)
        assert not any("side" in w for w in analysis.metadata.warnings)

    def test_a_substantial_unlabelled_third_person_withholds_only_the_ratio(
        self, engine
    ):
        """The labels still say who the rep and prospect are, so signals keep
        their attribution. It is the split between them that is unknowable."""
        content = _call(
            ("Rep", self.REP), ("Prospect", self.BUYER), ("Jordan", self.ENGINEER),
            seconds=(9.0, 8.0, 8.0),
        )
        assert self.roles(content)["Prospect"] is SpeakerRole.PROSPECT
        analysis = analyse(engine, content)
        assert analysis.talk_metrics.roles_uncertain is True
        assert analysis.dynamics.rep_talk_time_ratio is None
        assert analysis.dynamics.rep_talk_seconds == pytest.approx(9.0)
        warning = next(w for w in analysis.metadata.warnings if "side" in w)
        assert "Jordan" in warning
        assert "Prospect," not in warning.split(".")[0]

    def test_airtime_counts_even_when_few_words_were_transcribed(self, engine):
        """A third voice holding the floor in a poorly transcribed stretch is
        a small share of the words and a large share of the call."""
        analysis = analyse(engine, _call(
            ("Rep", self.REP), ("Prospect", self.BUYER), ("Jordan", "Right, so."),
            seconds=(9.0, 8.0, 30.0),
        ))
        assert analysis.talk_metrics.roles_uncertain is True
        assert analysis.dynamics.rep_talk_time_ratio is None

    def test_a_known_reps_monologue_is_still_flagged(self, engine):
        """Its length is measured, not a ratio, so doubt about a third person
        must not quietly remove the penalty."""
        analysis = analyse(engine, _call(
            ("Rep", self.REP), ("Prospect", self.BUYER), ("Jordan", self.ENGINEER),
            seconds=(200.0, 40.0, 60.0),
        ))
        assert analysis.talk_metrics.roles_uncertain is True
        assert RiskFlag.REP_MONOLOGUE in analysis.lead_score.risks
        assert RiskFlag.LOW_ENGAGEMENT not in analysis.lead_score.risks

    def test_an_undiarised_transcript_is_marked_uncertain_too(self, engine):
        analysis = analyse(engine, "We discussed pricing and it went well.")
        assert analysis.talk_metrics.roles_uncertain is True
        assert any("could not be inferred" in w for w in analysis.metadata.warnings)


class TestABookedMeetingIsANextStep:
    @pytest.mark.parametrize("line", [
        "Prospect: Tuesday works for me.",
        "Rep: Great, I'll send you an invite.",
    ])
    def test_no_warning_that_nothing_was_agreed(self, engine, line):
        _, analysis = engine.analyse_text(f"Rep: Hello.\nProspect: Hi.\n{line}\n", "x")
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert RiskFlag.NO_NEXT_STEP not in analysis.lead_score.risks

    def test_the_day_still_counts_as_a_date(self, engine):
        _, analysis = engine.analyse_text(
            "Rep: Hello.\nProspect: Thursday works.\n", "x"
        )
        assert {s.type for s in analysis.signals} >= {
            SignalType.NEXT_STEP, SignalType.TIMELINE,
        }


def test_sentiment_is_not_called_the_prospects_when_nobody_is_known(engine):
    _, analysis = engine.analyse_text("It was a great call. " * 5, "x")
    detail = next(
        c.detail for c in analysis.lead_score.components if c.name == "sentiment"
    )
    assert analysis.sentiment.prospect is None
    assert detail.startswith("Overall sentiment")
