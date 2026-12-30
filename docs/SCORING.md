# The lead score

The score is a fixed, weighted rubric that follows common sales-qualification
practice (BANT/MEDDIC). It was not trained on outcomes and has not been checked
against them. **Use it to order a call list. Do not read it as a probability of
closing.** Why a rubric: [ADR 0003](adr/0003-explainable-rubric-over-learned-model.md).

## The arithmetic

Positive components, weighted out of 100:

| Component | Weight | Source |
|---|---:|---|
| Need | 20 | `NEED`, `TECHNICAL_FIT` signals |
| Next step | 18 | `NEXT_STEP` signals, including an agreed day or a sent invite |
| Budget | 15 | `BUDGET` signals |
| Authority | 13 | `AUTHORITY` signals |
| Timeline | 12 | `TIMELINE`, `URGENCY` signals |
| Engagement | 12 | Prospect talk share + questions asked |
| Sentiment | 10 | Prospect sentiment level and trajectory |

Each component contributes `raw × weight`, where `raw ∈ [0,1]` is the strength of
the strongest matching signal plus a small corroboration bonus. Enthusiasm, competitor
and social-proof signals are reported but add no points.

Talk share is measured in seconds when the transcript is timed, and in words
otherwise. The `engagement` detail says which.

An agreed next step outranks enthusiasm by nearly two to one: a prospect who says
"this is amazing" and books nothing is a worse lead than a lukewarm one who puts
time in the diary. Need weighs most because a deal without a problem to solve does
not close.

### Penalties

Subtracted, capped at 35 points in aggregate:

| Risk | Penalty | Fires when |
|---|---:|---|
| No next step | 12 | No `NEXT_STEP` signal anywhere |
| No decision maker | 10 | Authority signal absent/weak, or an authority objection |
| Low engagement | 10 | Prospect spoke < 15% of words |
| Negative sentiment trend | 8 | Prospect sentiment declined > 0.25 across the call |
| Competitor incumbent | 8 | Competitor objection at severity ≥ 0.6 |
| Budget unconfirmed | 6 | Budget signal absent or weak |
| Rep monologue | 6 | An uninterrupted rep stretch > 150s (timed) or > 400 words (untimed) |

> **The rep-monologue penalty may be backwards.** 2.5 minutes is coaching guidance
> for discovery calls. Published cold-call research reports that successful cold
> calls have *longer* rep bursts, though its average of about 37 seconds is far
> below this trigger. It is the first number to calibrate
> ([#37](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/37)).

### Bands

| Band | Range |
|---|---|
| Hot | ≥ 72 |
| Warm | ≥ 48 |
| Cold | < 48 |
| Disqualified | Set only by a rejection, never by a low score |

## What disqualifies a call

A call is disqualified when the deal was turned down (`not_interested` or
`not_a_fit`), or on a need or competitor objection of severity 0.85 or more. One
matched phrase can therefore decide the whole call. Wrongly keeping a rejection
costs a second look and wrongly dropping one hides a "no", so anything unclear
stays disqualified.

**Rejections that do not count**

- **Between the prospect and another vendor.** "The other vendor said we're not a
  fit", or "we told the incumbent we're not interested in renewing".
- **About a date**, or about what they use today. "That doesn't fit our timeline",
  "our current tool doesn't fit".
- **Supposed or denied.** "I wouldn't say we're not interested", "if you're not
  interested, I'll hang up".
- **"No, thank you" once a meeting is booked**, when the rep asked "anything else?" or
  had just thanked them. To "shall I send the invite?" it is a refusal.

**Requests not to be contacted** ("stop calling me", "take us off your list", "remove
my number") end the call as `not_interested` on their own, even next to a day: "stop
calling me every week". Nothing takes them back.

**Rejections that are taken back.** All of these must hold:

| Condition | So this does not count |
|---|---|
| The same prospect agrees, after rejecting | A colleague agreeing, or anyone whose role is unknown |
| They agree to a weekday, e.g. "Tuesday works" or "let's do Tuesday" | "That works", "schedule a demo", "does Tuesday work?" |
| The phrase opens its clause | "I'll see if Tuesday works" |
| They do not call it off again | "On second thought, cancel that" |
| Nobody opted out anywhere in the call | "Take me off your list … Tuesday works" |
| The seller did not turn the deal down | "You're not a fit for our plan" |

Other weekday agreements include "see you Tuesday", "put me down for Friday"
and "Wednesday at 3 is good". The last form accepts whole hours written as
digits from 1 to 12.

The same agreement also stops an earlier objection from disqualifying, though its
penalty stays. Nothing is overridden silently: `outcome.superseded_rejection` has
the quote, and a warning names who said it.

**Known mistakes**

- *Stays disqualified:* a rep asking "so you're not interested?" whatever the answer,
  vendors known only by name ("Datadog said we're not a
  fit"), and "Tuesday at ten works" or "next week works".
- *Disqualified by mistake:* a limited request, such as "don't call me at lunch" or "we
  need our vendor to stop emailing us".
- *Refusal missed:* wordings the list does not have, such as "we'll pass" or "I'd
  rather you didn't ring". A day that is agreed and then called off still counts as
  booked, unless they had turned the deal down before.

## Which side each speaker is on

Signals, engagement and talk time all depend on who is selling, so **label the
speakers if you can**. Any number of people can be on each side.

| Side | Words that state it |
|---|---|
| Seller | `Rep`, `Representative`, `Agent`, `Seller`, `Salesperson`, `Sales …`, and `Customer`/`Client` followed by `Success`, `Support` or `Service(s)` |
| Buyer | `Prospect`, `Buyer`, `Customer`, `Client`, and `Lead` on its own |

Case, digits and separators are ignored, so `rep_1` and `AGENT-01` work. A label
that could be either (`Engineering Lead`, `Buyer's Agent`) states no side. If only
one side is labelled and one other person does the rest of the talking, that person
is the other side.

Without labels, the engine compares two speakers: who uses a seller's phrases, who
asks more questions, who spoke first. If that is close, or a third speaker carries
real weight, every role stays `unknown`.

**When more than 10% of the talk has no known side**,
`talk_metrics.roles_uncertain` is `true`. No talk ratio is reported (the two
`talk_metrics` ratios are `0`, the others `null`), engagement gets a neutral 6 of
12, and a warning names the speakers. Above 10%, the error could exceed the gap
published samples put between won and lost calls.

## Confidence

Reported separately from the score, on [0,1]:

```
0.35 × volume     (word count, saturating at 600)
0.30 × breadth    (distinct signals found, saturating at 6)
0.20 × diarised   (1.0 if speaker roles were inferred, else 0.4)
0.10 × sentiment confidence
0.05 × timed      (1.0 if the transcript carried timestamps, else 0.8)
```

A high score at low confidence means *promising but thin*. The dashboard warns
below 0.45.

## Tuning it for your funnel

The weights are a starting point, not a law. To adapt them:

1. Assemble a CSV of past calls with known outcomes:

   ```csv
   transcript_path,converted
   calls/acme-2024-03.txt,1
   calls/globex-2024-03.txt,0
   ```

2. Run the evaluation harness:

   ```bash
   python -m app.cli.main evaluate labelled_calls.csv
   ```

   It reports ROC AUC, the mean score separation between won and lost deals, and
   the conversion rate per band.

3. **A calibrated rubric shows monotonically decreasing conversion from hot to
   cold.** If yours does not, adjust `WEIGHTS` and `BAND_THRESHOLDS` in
   `backend/app/analysis/scoring.py` and re-run.

4. Bump `ENGINE_VERSION` in `domain/models.py`, then re-analyse stored calls so
   old and new scores are comparable:

   ```bash
   curl -X POST localhost:8000/api/v1/calls/<id>/reanalyse
   ```

   Every analysis records the engine version that produced it.

## Extending the lexicons

`backend/app/analysis/lexicons.py` is deliberately data, not code, so it can be
reviewed by someone who knows sales but not Python.

```python
SignalType.BUDGET: [
    ("we have budget", 0.95),   # near-certain
    ("pricing", 0.50),          # suggestive
],
```

A weight says how diagnostic the phrase is of real intent, not how enthusiastic it
sounds. How to add one, with a table of typical weights:
[CONTRIBUTING.md](../CONTRIBUTING.md#add-a-phrase).

- Prefer precision. A false "budget confirmed" costs more trust than a miss.
- Phrases match whole words, and one skipped function word is allowed: `send over`
  matches "send it over".
- Negation is handled for you, so do not add negated variants. A negator reaches
  three words forward and stops at the end of its sentence. The "no" in "no, I'm
  the decision maker" answers a question and negates nothing.
- Negation cancels an objection only if it is in `_DENIABLE_OBJECTIONS` in
  `signals.py`: "not too expensive" is no objection, "we don't have the
  bandwidth" still is.

## Conversation dynamics

A mostly **unscored** block computed from segment timings. Rationale:
[ADR 0006](adr/0006-conversation-dynamics-from-timings.md).

| Field | Meaning |
|---|---|
| `rep_talk_time_ratio` | Rep's share of attributed speaking **time** |
| `rep_talk_seconds`, `prospect_talk_seconds` | Summed turn durations |
| `longest_rep_monologue_s` | Longest uninterrupted rep stretch, in seconds |
| `interruptions_by_rep` / `_by_prospect` | Times one side began speaking while the other was, backchannels aside |
| `backchannels_by_rep` / `_by_prospect` | Short acknowledgements ("right", "mm-hm") over someone who kept talking |
| `overtalk_seconds` | Total airtime with both parties speaking |
| `rep_response_latency_s` / `prospect_…` | Mean silence before each side replies |
| `rep_speech_rate_wpm` / `prospect_…` | Words per minute over time actually spent speaking |
| `dead_air_ratio` | Share of the call nobody was speaking, whether or not their side is known |
| `prospect_share_by_third` | Prospect's share of talk time in each third of the call |
| `observations` | Plain-language notes, each naming the number behind it |

Only talk-time ratio and monologue length reach the score, because only they have
published associations with outcomes. The rest carry no weight until there is data
to justify one.

- **A backchannel** lasts at most 2 seconds, uses only words in the `BACKCHANNELS`
  list, and leaves the other person talking. Any other overlap is an interruption.
- **Backchannel counts are a minimum.** Exports with abutting cues show none, and
  transcript cleaning removes "um", "uh" and "mmhmm" first.
- **Before engine 1.3.0** interruption counts included backchannels. Re-analyse to
  separate them.

### Getting timings

Without per-segment timings `available` is `false` and nothing is estimated. Timed
formats are **WebVTT**, **SRT** and **AWS Transcribe JSON**;
`examples/transcripts/stark-timed-discovery.vtt` is an example.
The metric `callsense_conversation_dynamics_total{available="false"}` counts calls
that arrived without them.
