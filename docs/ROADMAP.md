# Roadmap

Ordered by value for effort. Items link to an issue where one exists. Who this is
for and why some items were rejected: [PRODUCT.md](PRODUCT.md). Smaller work for the
next release is in the [1.0.0 milestone](https://github.com/aaron-seq/ML-voice-lead-analysis/milestone/1).

## Now: make the score trustworthy

The score has never been checked against whether leads convert. Nothing else
matters as much.

| Item | Done when |
|---|---|
| Calibrate against real outcomes ([#42](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/42)) | AUC and per-band conversion on at least 200 labelled calls are in [SCORING.md](SCORING.md), good or bad |
| Settle the rep-monologue penalty ([#37](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/37)) | It rests on measured outcomes, or it no longer affects the score |
| Inter-rater baseline | Two people label the same 50 calls, and their agreement is reported next to the engine's |
| Lexicon coverage report ([#54](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/54)) | A command shows what share of prospect turns matched nothing |

## Next: fit into a real workflow

| Item | Notes |
|---|---|
| First tagged release and package | Gives operators a version to pin and developers something to install |
| CRM sync ([#57](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/57)) | HubSpot first: write score, outcome and next actions to the contact |
| Audio input ([#36](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/36)) | A two-day spike decides whether to build it. It would need the project's first job queue |
| Retention ([#56](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/56)) and redaction | Purge calls after a set time; mask card numbers, emails and addresses |
| Upgrade path for the database ([#60](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/60)) | Needed before a feature that adds a column |

## Later, once there are users

- Rep scorecards, account timelines and comparing calls
- Human corrections that become evaluation labels
- Weekly digests and alerts
- SSO and per-team data isolation
- A normalised signals table, which removes the analytics limit described in
  [API.md](API.md)
- Prosody ([#43](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/43)),
  unscored, and only if audio input ships
- Embedding-based detection, a learned score beside the rubric, more languages.
  Each trades away some of the ability to check the reasoning

## Not planned

- **A hosted service.** Self-hosting is the point.
- **Real-time coaching during a call.** It has different latency constraints.
- **Replacing the CRM.** CallSense should feed one.
- **A conversion probability without outcome data.** It would be a made-up number.

## How to help

1. **Labelled calls**, anonymised, with whether each one converted
   ([#42](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/42)).
2. **Phrases your team hears** that the engine misses.
3. **Parsers** for transcript formats it does not read.

New here? Start with a
[good first issue](https://github.com/aaron-seq/ML-voice-lead-analysis/labels/good%20first%20issue). See
[CONTRIBUTING.md](../CONTRIBUTING.md). What has shipped is in the
[changelog](../CHANGELOG.md).
