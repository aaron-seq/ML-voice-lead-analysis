# The lead score

## What it is, and what it is not

The score is a **transparent weighted rubric** encoding standard sales
qualification practice (BANT/MEDDIC). It is not a model trained on conversion
outcomes.

That distinction is the point. A supervised model needs labelled outcomes — did
this lead convert? — which this project ships without. The previous codebase
trained a classifier on **synthetic data** and reported "85%+ accuracy" in its
README; that number described how well a model reproduced random numbers it had
generated itself. A documented rubric is honest about being a rubric, is
auditable line by line, and gives a sales team something they can argue with.

**Use the score to prioritise a call list consistently. Do not read it as a
probability of closing.**

## The arithmetic

Positive components, weighted out of 100:

| Component | Weight | Source |
|---|---:|---|
| Need | 20 | `NEED`, `TECHNICAL_FIT` signals |
| Next step | 18 | `NEXT_STEP` signals |
| Budget | 15 | `BUDGET` signals |
| Authority | 13 | `AUTHORITY` signals |
| Timeline | 12 | `TIMELINE`, `URGENCY` signals |
| Engagement | 12 | Prospect talk share + questions asked |
| Sentiment | 10 | Prospect sentiment level and trajectory |

Each component contributes `raw × weight`, where `raw ∈ [0,1]` is the strength of
the strongest matching signal plus a small corroboration bonus.

**Talk share is measured in seconds when the transcript is timed**, and in words
otherwise. These are not the same quantity: two speakers at different speech
rates produce different word counts for identical airtime, and published vendor
samples separate won from lost calls by around five points of *time* share — a
margin a word-count proxy can swallow. The `engagement` component names which
basis it used in its `detail` string, and the dashboard labels the figure "of
airtime" or "of words". See [ADR 0006](adr/0006-conversation-dynamics-from-timings.md).

**Why these weights.** An agreed next step is the strongest single predictor that
a deal advances, which is why it outranks enthusiasm by nearly two to one — a
prospect who says "this is amazing" and books nothing is a worse lead than one
who is lukewarm and puts time in the diary. Need is weighted highest because a
deal without a problem to solve does not close regardless of the other four.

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

The cap exists so risk flags cannot drive an otherwise-strong call to zero.

> **The rep-monologue flag is the least defensible number in this rubric, and
> it may well be backwards for this product.** 2.5 minutes is widely repeated
> coaching guidance for discovery calls, not a validated predictor. The
> published *cold-call* research points the other way: successful cold calls
> are reported to contain **longer** rep bursts, not shorter — one analysis puts
> the average longest burst in a successful cold call at around 37 seconds,
> with longer being better. This product is aimed at cold calls. The flag is
> retained because it predates the move to timings and costs only 6 points, but
> it is the first thing to calibrate once labelled outcomes exist, and the
> honest answer today is that we do not know its sign. Tracked as a GitHub
> issue.

### Bands

| Band | Range |
|---|---|
| Hot | ≥ 72 |
| Warm | ≥ 48 |
| Cold | < 48 |
| Disqualified | — set only by explicit rejection |

**`DISQUALIFIED` is not a score threshold.** It is applied only when the prospect
actually rejected the offering (outcome `not_interested` / `not_a_fit`, or a
need/competitor objection at severity ≥ 0.85). A call that simply produced few
signals is a *cold* lead, not a dead one. Collapsing the two would make "show me
disqualified leads" return every thin transcript.

### A rejection the prospect reverses is not a rejection

A rejection outranks every positive outcome and overrides the arithmetic, so
historically one matched phrase decided the whole call. *"The other vendor said
we're not a fit for them, which is why I'm talking to you"* disqualified a call
scoring 72.4, above the hot threshold, in which the prospect then booked a
demo.

The rule now is that **the prospect's final word wins**. A rejection is
superseded when, *later* in the call, the prospect agrees a concrete meeting.
All three conditions matter, and each one blocks a way a real rejection could
otherwise slip through:

| Condition | Why it is required |
|---|---|
| The booking comes **after** the last rejection | Booking and then rejecting is a cancelled deal and still disqualifies. Ordering is by segment, then by position within it. |
| The **prospect** agreed it | A rep cannot book a meeting on the prospect's behalf. Undiarised calls, where nobody can tell who spoke, keep the old precedence. |
| It is a **concrete** booking (lexicon weight ≥ 0.85) | `meeting_booked` also contains polite agreement such as "that works" and "works for me", which a prospect says just as easily when agreeing to be taken off a list. The phrases at or above the threshold name a day, a slot or a calendar. |

`next_step` signals deliberately do not count: they include "send me something",
the classic brush-off.

An override is never silent. `outcome.superseded_rejection` carries the
rejection that was overridden, and the analysis adds a warning quoting it so a
reviewer can listen to that part of the call.

What this does **not** fix: a standalone third-party rejection with nothing
else in the call is still disqualified, because without a later commitment
there is nothing to weigh it against. Telling *"my boss wasn't interested"*
apart from *"I'm not interested"* needs subject attribution, which is tracked
separately.

## Which side each speaker is on

Signals, sentiment, engagement and talk time all depend on who is selling, so
**label the speakers in your transcript if you can**. A label settles its
speaker's side, and any number of people can be on each side:

| Side | Words that state it |
|---|---|
| Seller | `Rep`, `Representative`, `Agent`, `Seller`, `Salesperson`, `Sales …`, and `Customer`/`Client` followed by `Success`, `Support` or `Service(s)` |
| Buyer | `Prospect`, `Buyer`, `Customer`, `Client`, and `Lead` on its own |

- Whole words only, in any case, ignoring digits and separators: `rep_1`,
  `Prospect 2`, `AGENT-01`.
- A job title does not change sides. `Sales Lead` is a seller, `Prospect - Head
  of Sales` a buyer. `Engineering Lead` could be either, so it states no side.
- A label that names both sides (`Buyer's Agent`) states neither.
- When only one side is labelled and one other person does the rest of the
  talking, that person is on the other side.

**Without labels**, the engine compares two speakers: who uses a seller's
phrases, who asks more questions, who spoke first. That only works for two. If
the evidence is close, or a third speaker carries real weight, every role stays
`unknown` rather than being guessed.

### When the sides are uncertain

If more than **10% of the talk** (by words or by airtime, whichever is larger)
is from speakers whose side is unknown, `talk_metrics.roles_uncertain` is `true`
and the call is not split in two:

- No talk ratio. `dynamics.rep_talk_time_ratio` and `prospect_share_by_third`
  are `null`, both `talk_metrics` ratios are `0`, the CSV export leaves them
  blank, and the dashboard shows "—".
- Engagement is scored neutrally (6 of 12 points) and the low-engagement risk is
  not judged. A long stretch by a labelled rep is still flagged, because its
  length does not depend on anyone else.
- A warning says how much of the talk is unplaced, names the speakers and says
  how to label them.

Why 10%: leaving out a share *u* of the talk moves the rep's ratio *r* by at most
*u* × max(*r*, 1 − *r*). At 10% that is five to six points on a normally balanced
call, about the gap published samples put between won and lost calls. A third
voice saying "sorry, wrong room" stays well under it and changes nothing.

## Confidence

Reported separately from the score, on [0,1]:

```
0.35 × volume     (word count, saturating at 600)
0.30 × breadth    (distinct signals found, saturating at 6)
0.20 × diarised   (1.0 if speaker roles were inferred, else 0.4)
0.10 × sentiment confidence
0.05 × timed      (1.0 if the transcript carried timestamps)
```

A high score at low confidence means *promising but thin*, not *probably hot*.
The dashboard shows a warning below 0.45.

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

Weights reflect **how diagnostic a phrase is of genuine intent**, not how
enthusiastic it sounds. "What's the pricing?" is a stronger buying signal than
"this is great."

Guidelines:

- Prefer precision. A false "budget confirmed" costs far more trust than a miss.
- Phrases match on token sequences with word boundaries, so `cost` will not fire
  inside `costume`.
- One skipped function word is tolerated: `send over` matches "send it over".
- Negation is handled automatically — do not add negated variants as signals.
- Add a test in `tests/unit/test_analysis.py` alongside any new phrase.
- `TestLexiconHygiene` fails the build if a phrase appears under two signal
  types, because the resulting strength would depend on dictionary ordering.

## Conversation dynamics

A separate, mostly **unscored** block on every analysis, computed from segment
timings. Full rationale in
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

**Only two of these reach the score.** Talk-time ratio feeds the `engagement`
component and monologue length feeds the `rep_monologue` risk, because both
have published associations with call outcomes. The rest — interruptions,
backchannels, latency, speech rate, dead air, trajectory — are reported and charted but carry
no weight. There is coaching guidance for them and no outcome study, and this
project has no labelled conversion data to calibrate against
([ADR 0003](adr/0003-explainable-rubric-over-learned-model.md)). Giving them
weights would invent precision.

Honest limits:

- **Interruptions are told apart from backchannels by rule, not by intent.** An
  overlap is a backchannel only if it lasts at most 2 seconds, consists entirely
  of words in the `BACKCHANNELS` list in `lexicons.py`, and leaves the other
  person talking: they outlast it or speak next. Everything else is an
  interruption, including "right, but let me stop you there". Neither is scored.
- **Backchannel counts are a minimum.** Only overlapping speech is counted, so an
  export that gives each speaker separate, abutting cues shows none. Diarisers
  are at their weakest on short overlapping words. And transcript cleaning
  removes "um", "uh" and "mmhmm" before analysis, so a cue holding nothing else
  counts as neither. "Mm-hmm", "mhm" and "uh-huh" survive and are counted.
- **Analyses from before engine 1.3.0** have no backchannel count, and their
  interruption counts include them. Re-analyse the call to separate the two.
- **`prospect_share_by_third` is the useful one.** A prospect whose share climbs
  from 20% to 55% warmed up; one who falls from 50% to 10% disengaged. Both
  average to an unremarkable 35%, which is all a single talk ratio would show.

### Getting timings

Every field is `null` and `available` is `false` unless the transcript carries
per-segment timings. Nothing is estimated from word counts — a fabricated
duration corrupts every per-minute figure downstream.

Supported timed formats: **WebVTT**, **SRT**, **AWS Transcribe JSON**. Plain
text `Rep:` / `Prospect:` transcripts are untimed by nature.

`examples/transcripts/stark-timed-discovery.vtt` is a worked example.
`callsense_conversation_dynamics_total{available="false"}` tracks how much of
your corpus is missing timings, which is a property of your transcript export
rather than of this service.
