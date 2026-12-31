"""Which refusals end a call, and which words only look like one.

Two mistakes are possible. Contacting somebody who asked not to be contacted is the
worse one, so an unclear case counts as a refusal. Throwing away a good lead because
of an unrelated "not interested" is the other.
"""

from __future__ import annotations

import pytest

from app.analysis.engine import AnalysisEngine
from app.domain.models import CallOutcomeLabel, LeadBand

OPENING = (
    "Rep: Hi, this is Tom calling from Northwind, thanks for making the time.\n"
    "Prospect: We're struggling with manual reporting and we have budget for this. "
    "It's my decision.\n"
)


@pytest.fixture(scope="module")
def analyse():
    engine = AnalysisEngine()

    def run(*lines: str):
        return engine.analyse_text(OPENING + "\n".join(lines), call_id="c")[1]

    return run


def is_refused(analysis) -> bool:
    return analysis.lead_score.band is LeadBand.DISQUALIFIED


OPT_OUTS = [
    "No. Do not call me again.",
    "Please don't contact me again.",
    "Don't contact us.",
    "Don't ever call me again.",
    "Never call this number again.",
    "Don't call here anymore.",
    "I told you not to call me.",
    "Remove me from your list.",
    "Please remove my number from your list.",
    "Can you take us off your calling list?",
    "Take me off.",
    "Delete my number.",
    "Lose my number.",
    "Unsubscribe me.",
    "I'd like to opt out.",
    "Quit calling me.",
    "Stop ringing us.",
    "Would you please stop calling.",
    "No more calls please.",
    "We don't want any more calls.",
    "I don't want to be contacted.",
    "Leave us alone.",
    "Stop emailing me.",
]


class TestOptOut:
    @pytest.mark.parametrize("words", OPT_OUTS)
    def test_it_ends_the_call_by_itself(self, analyse, words):
        analysis = analyse(
            "Rep: Shall we set up a demo this month?",
            f"Prospect: {words}",
            "Rep: Understood.",
        )
        assert is_refused(analysis)
        assert analysis.outcome.label is CallOutcomeLabel.NOT_INTERESTED
        assert analysis.outcome.evidence[0].quote == words

    @pytest.mark.parametrize("words", OPT_OUTS)
    def test_agreeing_a_day_does_not_take_it_back(self, analyse, words):
        assert is_refused(analyse(
            f"Prospect: Not interested. {words}",
            "Rep: By Friday?",
            "Prospect: Friday works.",
        ))

    def test_the_rep_confirming_it_is_enough(self, analyse):
        assert is_refused(analyse(
            "Prospect: Honestly, enough of this.",
            "Rep: Understood, I'll take you off our list.",
        ))

    @pytest.mark.parametrize("words", [
        "Yes, why don't you call me tomorrow?",
        "Just don't call before ten.",
        "Don't call me before Thursday, I'm travelling.",
        "Don't call me now, I'm driving. Tomorrow is better.",
        "Our current vendor? They never call us back.",
        "We want to stop calling customers by hand.",
        "We had to stop emailing spreadsheets around.",
        "We don't call it a pipeline here.",
        "Our unsubscribe rate went up last year.",
        "Can you delete our data when the contract ends?",
        "Don't email me the deck, I have it already.",
    ])
    def test_other_uses_of_the_words(self, analyse, words):
        assert not is_refused(analyse(f"Prospect: {words}", "Rep: Sure."))

    @pytest.mark.parametrize("words", [
        "If you like I can take you off the list, or shall we talk?",
        "Let me take you off speaker.",
    ])
    def test_a_rep_offering_it_is_not_the_prospect_asking(self, analyse, words):
        assert not is_refused(analyse(f"Rep: {words}", "Prospect: No, go on."))


class TestAfterABooking:
    def test_declining_the_invite_is_a_refusal(self, analyse):
        assert is_refused(analyse(
            "Prospect: Tuesday works.",
            "Rep: Great, shall I send the invite?",
            "Prospect: No, thank you. I changed my mind.",
        ))

    @pytest.mark.parametrize("question", [
        "Is there anything else I can help with?",
        "Any other questions for me?",
    ])
    def test_declining_something_extra_is_not(self, analyse, question):
        assert not is_refused(analyse(
            "Prospect: Tuesday works.", f"Rep: Great. {question}",
            "Prospect: No, thank you.",
        ))

    def test_returning_the_thanks_is_not(self, analyse):
        assert not is_refused(analyse(
            "Rep: I'll send you an invite. Thank you so much for your time.",
            "Prospect: No, thank you! This was really helpful.",
        ))

    def test_thanks_followed_by_a_question_still_asks(self, analyse):
        assert is_refused(analyse(
            "Rep: Thanks for your time, would you like a demo?",
            "Prospect: No, thank you.",
        ))

    @pytest.mark.parametrize("words", [
        "On second thought, cancel that.", "Actually, I changed my mind.",
        "Actually, Tuesday doesn't work after all.",
    ])
    def test_calling_it_off_again_brings_the_rejection_back(self, analyse, words):
        lines = ["Prospect: We're not interested.", "Rep: Tuesday?",
                 "Prospect: Tuesday works.", "Rep: OK."]
        assert not is_refused(analyse(*lines))
        assert is_refused(analyse(*lines, f"Prospect: {words}"))
        # A new day after that counts again.
        assert not is_refused(
            analyse(*lines, f"Prospect: {words}", "Prospect: Friday works for that.")
        )

    def test_a_day_for_the_removal_takes_nothing_back(self, analyse):
        assert is_refused(analyse(
            "Prospect: Not interested, delete my data please.",
            "Rep: We can delete it by Friday.",
            "Prospect: Friday works.",
        ))

    @pytest.mark.parametrize("words", [
        "Tuesday works better for them, but I'm not part of it.",
        "Tuesday works fine for Gong.",
    ])
    def test_a_day_that_suits_somebody_else_takes_nothing_back(self, analyse, words):
        assert is_refused(analyse(
            "Prospect: We're not interested.",
            "Rep: Could I at least show your team?",
            f"Prospect: {words}",
        ))

    def test_the_seller_repeating_their_own_verdict_still_decides(self, analyse):
        assert is_refused(analyse(
            "Rep: Like I said, you're not a fit for us.",
            "Prospect: OK, Friday works then.",
        ))


class TestSupposedOrDenied:
    @pytest.mark.parametrize("line", [
        "Rep: If you're not interested I'll hang up, fair?",
        "Rep: And if it's not a fit we part as friends.",
        "Rep: Tell me whether you're just not interested.",
        "Prospect: It's not that we're not interested, I just need the numbers.",
        "Prospect: I'm not saying we're not interested.",
        "Prospect: I wouldn't say we're not interested.",
        "Prospect: Our current tool doesn't fit the way our team works.",
        "Prospect: It doesn't fit the way our team works any more.",
    ])
    def test_it_does_not_end_the_call(self, analyse, line):
        assert not is_refused(analyse(line, "Prospect: Next week works for me."))

    @pytest.mark.parametrize("words", [
        "If you must know we're not interested.",
        "We looked at it, and it doesn't fit the way our team works.",
        "Our current tool is fine and yours doesn't fit.",
        "We have budget and it is my decision but we are not interested may i ask "
        "you to stop",
        "No, we're not interested this month or any other month.",
    ])
    def test_a_real_refusal_nearby_still_does(self, analyse, words):
        assert is_refused(analyse(f"Prospect: {words}"))


class TestDeniedLockIn:
    @pytest.mark.parametrize("words", [
        "We're not happy with our current vendor at all.",
        "We're not under contract with anybody.",
        "We're not locked into anything.",
    ])
    def test_not_being_tied_to_a_vendor_is_no_objection(self, analyse, words):
        analysis = analyse(f"Prospect: {words}")
        assert not analysis.objections
        assert not is_refused(analysis)


class TestEvidence:
    def test_a_long_turn_is_quoted_where_the_phrase_is(self, analyse):
        filler = "We looked at several things over the summer and talked a lot. " * 8
        analysis = analyse(f"Prospect: {filler}We are not interested. {filler}")
        quote = analysis.outcome.evidence[0].quote
        assert "not interested" in quote
        assert len(quote) <= 230
        assert quote.startswith("…")
        assert quote.endswith("…")


class TestWhoeverPicksUpThePhone:
    """Roles guessed from the talk are often swapped on short cold calls, because
    the prospect is the one who asks the questions."""

    @pytest.mark.parametrize(("prospect", "rep"), [("spk_0", "spk_1"), ("Ann", "Dana")])
    @pytest.mark.parametrize("words", [
        "Stop calling me.", "No. Take me off your list.", "Unsubscribe me, please.",
    ])
    def test_a_guessed_seller_can_opt_out(self, engine, prospect, rep, words):
        _, analysis = engine.analyse_text(
            f"{prospect}: Hello?\n{rep}: Hi, it's Dana from Acme.\n"
            f"{prospect}: What are you selling?\n{rep}: Phones.\n{prospect}: {words}\n",
            "x",
        )
        assert is_refused(analysis)

    def test_thanks_at_the_start_do_not_make_a_refusal_polite(self, analyse):
        assert is_refused(analyse(
            "Rep: Hi, it's Dana from Acme, thanks for taking my call.",
            "Prospect: No, thank you.",
        ))
        assert is_refused(analyse(
            "Rep: I'd love to show you a demo next week. Thank you.",
            "Prospect: No, thank you.",
        ))


class TestEverydayWordings:
    @pytest.mark.parametrize("words", [
        "Take me off of your list.", "I said stop calling.", "You can stop calling now.",
        "Stop calling this office.", "Stop calling my business.",
        "Stop calling every day.", "Put me on your do not call list.",
        "I asked to be removed from your list.", "Take this number off your list.",
        "Please stop sending me emails.", "I don't want to hear from you again.",
        "Opt me out, please.", "No more sales calls, please.",
        "Please don't reach out again.", "We don't want any sales calls.",
        "Don't bother calling again.", "Remove our company from your list.",
        "I told you people not to call me again.", "I don't want you guys calling me.",
        "Stop your calls.", "Stop spamming us.", "We do not wish to be contacted.",
    ])
    def test_requests_not_to_be_contacted(self, analyse, words):
        assert is_refused(analyse(
            "Rep: Great, shall I send the invite for Tuesday?", f"Prospect: {words}"
        ))

    @pytest.mark.parametrize("words", [
        "No thanks.", "We aren't interested.", "We're no longer interested.",
        "This is not a good fit.", "It isn't a fit for us.",
        "Your tool doesn't fit us anymore.", "This is not a fit any more.",
    ])
    def test_refusals(self, analyse, words):
        assert is_refused(analyse("Rep: Would you like a demo?", f"Prospect: {words}"))

    @pytest.mark.parametrize("words", [
        "Our leads do not call us back.", "We don't want to lose our number.",
        "Can you remove us from the trial plan and put us on the paid one?",
        "Our support reps never call us back.", "I always forget our number.",
        "We don't want calls to get lost.", "No more calls falling through the cracks.",
        "We want customers to stop calling the office.",
    ])
    def test_ordinary_talk(self, analyse, words):
        assert not is_refused(analyse(f"Prospect: {words}", "Prospect: Send me a quote."))

    @pytest.mark.parametrize("words", [
        "I've taken you off the waiting list.", "I'll remove you from the old plan.",
    ])
    def test_a_rep_talking_about_another_list(self, analyse, words):
        assert not is_refused(analyse(f"Rep: {words}", "Prospect: Great, send me a quote."))

    @pytest.mark.parametrize("words", [
        "Scratch that.", "We've changed our minds.", "Please cancel the meeting.",
        "Tuesday won't work after all.", "Actually, don't bother.",
    ])
    def test_calling_the_day_off(self, analyse, words):
        assert is_refused(analyse(
            "Prospect: We're not interested.", "Rep: Tuesday?",
            "Prospect: Tuesday works.", "Rep: OK.", f"Prospect: {words}",
        ))


class TestCancelledMeeting:

    @pytest.mark.parametrize("words", [
        "Can you cancel that?", "On second thought, no.", "No cancel that.",
    ])
    def test_direct_withdrawal_restores_the_prior_refusal(self, analyse, words):
        analysis = analyse("Prospect: We're not interested.", "Rep: Tuesday?",
                           "Prospect: Tuesday works.", "Rep: OK.", f"Prospect: {words}")
        assert analysis.outcome.label is CallOutcomeLabel.NOT_INTERESTED
        assert is_refused(analysis)
        assert not any("Send the calendar invite" in a.action for a in analysis.next_actions)

    @pytest.mark.parametrize("words", [
        "On second thought, cancel that.", "Actually, I changed my mind.",
        "Tuesday doesn't work after all.", "Please cancel the meeting.",
        "Scratch that.", "Actually, don't bother.",
    ])
    def test_withdrawn_booking_is_not_an_invitation(self, analyse, words):
        analysis = analyse("Prospect: Tuesday works.", "Rep: Good.",
                           f"Prospect: {words}")
        assert analysis.outcome.label is not CallOutcomeLabel.MEETING_BOOKED
        assert all("Send the calendar invite" not in a.action for a in analysis.next_actions)

    @pytest.mark.parametrize("words", [
        "We'll cancel it with our old vendor.", "Please cancel the old contract.",
        "Don't cancel it.", "If we cancel it, I'll tell you.",
        "Our vendor said cancel that.", "On second thought, let's discuss pricing too.",
        "On second thought, we'll cancel it with our old vendor.",
        "Can you cancel that contract?", "Did you cancel that?", "Can you cancel? That order.",
        "No cancel that order.", "No don't cancel that.", "On second thought, no rush.",
        "If we need to, can you cancel that?", "On second thought, no?",
    ])
    def test_other_cancellation_does_not_undo_booking(self, analyse, words):
        assert analyse("Prospect: Tuesday works.", f"Prospect: {words}").outcome.label is (
            CallOutcomeLabel.MEETING_BOOKED
        )

    @pytest.mark.parametrize("lines", [
        ("Prospect: Tuesday works.", "Prospect: Cancel that.", "Prospect: Friday works."),
        ("Prospect: Tuesday works. Cancel that. Friday works.",),
    ])
    def test_another_day_after_cancellation_is_booked(self, analyse, lines):
        analysis = analyse(*lines)
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.next_actions[0].action.startswith("Send the calendar invite")
        assert any(e.matched_phrase == "friday works" for e in analysis.outcome.evidence)
        assert all(e.matched_phrase != "tuesday works" for e in analysis.outcome.evidence)

    def test_cancelled_meeting_does_not_become_a_rejection(self, analyse):
        analysis = analyse("Prospect: Tuesday works.", "Prospect: Cancel that.")
        assert analysis.outcome.label is CallOutcomeLabel.NO_CLEAR_OUTCOME
        assert analysis.outcome.evidence[0].matched_phrase == "cancel that"
        assert not is_refused(analysis)

    def test_a_rep_offer_after_cancellation_does_not_rebook_it(self, analyse):
        analysis = analyse("Prospect: Tuesday works.", "Prospect: Cancel that.",
                           "Rep: I'll send an invite anyway.")
        assert analysis.outcome.label is not CallOutcomeLabel.MEETING_BOOKED

    def test_another_prospects_standing_agreement_is_not_cancelled(self, analyse):
        analysis = analyse("Prospect A: Tuesday works.", "Prospect B: Wednesday works.",
                           "Prospect B: Cancel that.")
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED

    def test_unrelated_cancellation_does_not_restore_old_rejection(self, analyse):
        analysis = analyse("Prospect: We're not interested.", "Rep: Tuesday?",
                           "Prospect: Tuesday works.",
                           "Prospect: We'll cancel it with our old vendor.")
        assert analysis.outcome.label is CallOutcomeLabel.MEETING_BOOKED
        assert analysis.outcome.superseded_rejection is not None
