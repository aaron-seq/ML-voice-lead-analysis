# Product notes

Who CallSense is for, what it is compared with, and why some things are not
being built. Researched December 2026 from public sources. No user has been
interviewed, so treat the needs below as hypotheses unless a source is given.

## Position

For small English-speaking sales teams that already have call transcripts,
CallSense is a self-hosted scorer that uses no LLM, shows the quote behind every
point, and tells you the score is not yet validated against outcomes.

## Who it is for

| Segment | Job | Evidence | Main reason not to adopt |
|---|---|---|---|
| Small B2B sales team with transcripts (primary) | "Show me which calls to chase and what went unanswered, with the quote" | Moderate: HubSpot users [ask to get transcripts out for analysis](https://community.hubspot.com/t/export-call-transcripts/83944) | Score is unvalidated; no CRM sync; a chatbot prompt is close at hand |
| Developer adding call analysis to a CRM or dialer | "Give me structured signals with quotes through an API" | Weak | No published package or release |
| Organisation that cannot send calls to a vendor | "Analyse them on our own machines" | Strong for local transcription, none found for sales scoring | No audio input, retention or redaction |

## Alternatives

Read from each project's own documentation. "–" means not mentioned there, which
is not proof that it is missing.

| | CallSense | [Sales Coach](https://github.com/Yz613/Sales-Coach) | [Playcall](https://github.com/Dphenomenal101/playcall) | [Gong](https://www.gong.io) |
|---|---|---|---|---|
| Licence | MIT | MIT | MIT | Proprietary |
| Runs without a cloud account | Yes | Yes | No | No |
| Scores without an LLM | Yes | Yes | No | – |
| Evidence shown for the score | Yes | Yes | – | – |
| Command to test scores against outcomes | Yes | – | – | – |
| Talk-time and latency metrics | Yes | – | – | Yes |
| Audio input | No | Yes | Yes | Yes |
| CRM write-back | No (CSV) | HubSpot | – | Yes |

Sales Coach is the closest alternative and does more today. What would set
CallSense apart is a published calibration result: none of the open-source
projects checked reports one.

## Decisions

| Candidate | Decision | Why |
|---|---|---|
| Calibration against real outcomes ([#42](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/42)) | First, blocked on data | The largest gap. Needs about 200 real calls with outcomes; synthetic outcomes are ruled out |
| Limit shared by several workers ([#41](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/41)) | Build, in PostgreSQL | Documented multi-worker setups multiplied the limit. No new service needed |
| Audio input ([#36](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/36)) | Spike first | A wrong speaker label puts a quote in the wrong mouth and gives a confidently wrong score. See below |
| Rep-monologue penalty ([#37](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/37)) | Owner to decide | Proposal: keep showing the flag, stop scoring it until data supports it |
| Prosody from audio ([#43](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/43)) | Not now | Needs audio first, and carries bias and consent risks |
| Conversion probability | No | Without labelled outcomes the number would be invented |
| Real-time coaching, hosted service | No | Different products |

### Audio spike

Try recordings with one speaker per channel first: they need no diarisation.
Build only if, on ten consented two-party calls with corrected transcripts:

- no call collapses to one speaker, and 95% of words have the right speaker
- nine of ten land in the same band as the human transcript
- word error rate is at most 20%, and processing is no slower than real time
- every model has a written licence and needs no account or network access

If only the two-channel recordings pass, build only that.
