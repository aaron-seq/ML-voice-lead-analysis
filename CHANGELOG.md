# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/). Every stored analysis
also records the engine version that produced it.

## [1.0.0] - Unreleased

The first release. The entries say what changed for anyone who ran `main` before
it. Engine 1.1.0 becomes 1.3.0: re-analyse stored calls to bring them up to date.

### Added

- `pip install ./backend` installs the `callsense` command.
- `RATE_LIMIT_BACKEND=postgres` shares one rate limit between all workers (#41).
- A warning, and a column in the CSV export, when a booked meeting overrides an
  earlier rejection (#40).
- Conversation dynamics count short listening sounds such as "mm-hm" (#39).
- UTF-16 and Windows-1252 files, AssemblyAI JSON, and labels written as
  `00:12 Name:`, `**Name:**` or on a line of their own.
- Edits and failed uploads are in the audit log.
- Scores of 30 calls are pinned, and a pull request that moves one has to raise the
  engine version (#45).
- One-command setup, a dev container, and issue and pull request templates.

### Changed

- **Docker Compose reads all of `.env`, and publishes its ports on this machine
  only.** Set `BIND_ADDRESS` to open them to others.
- `/health/ready` no longer returns the environment name or the reason for a
  failure. The reason is in the log.
- A transcript over `MAX_UPLOAD_BYTES` returns 413, not 400, and larger requests are
  refused before they are read.
- With three or more speakers and no labels, no talk ratio is reported, instead of
  one that may be wrong (#44).
- `callsense import` exits with an error if any file failed.
- Deleting a call returns 502, and keeps the call, if its transcript cannot be
  removed. It used to report success.
- A call's details no longer include `source_uri`, and the audit log no longer
  includes titles.
- Next.js 16.5 and ESLint 10.

### Fixed

- A rejection made to another vendor, or taken back by agreeing a day, no longer
  disqualifies a lead. A request not to be contacted always does (#40).
- Curly apostrophes, wrapped lines and roles given in JSON were ignored, which could
  lose speech or swap the two sides.
- Agreeing a day or sending an invite counts as a next step. Such calls were scored
  as if nothing had been agreed.
- "Take us off your list", "do not contact us again", "no more calls" and similar
  requests now end a call as not interested. Only "stop calling me" and "don't call
  me again" did.
- Speakers whose name holds a comma, quotes or a phone number, and two speakers in
  one subtitle cue, were merged with whoever spoke before.
- Speech that ends in a time ("let's meet Tuesday 10:30") was dropped from files with
  names and times on a line of their own.
- Long repetitive transcripts took minutes to analyse.
- "No, we have budget" counts as budget, and "not too expensive" is no objection.
- Uploads could report success before the database had saved them.
- A large transcript no longer blocks every other request.
- Reply times were wrong when someone said "mm-hm" during a long turn.
- The dashboard's CSV export works with authentication on, and the list refreshes
  after a call is re-analysed.
- The dashboard can retry a failed request and a call that was never analysed, shows
  an opened call on a phone, and has readable band colours in dark mode.
- A server that stops during an upload no longer leaves a transcript nobody can find.
- Some workers failed when several started at once on an empty database.
- S3 storage lacked its dependency.

### Security

- Dependencies with known vulnerabilities were upgraded.
- Error messages, readiness checks, the CSV export and the handling of large requests
  were hardened.

[1.0.0]: https://github.com/aaron-seq/ML-voice-lead-analysis/commits/main
