<div align="center">

# CallSense

**Find out which sales calls to chase, with the quotes that show why.**

[![CI](https://github.com/aaron-seq/ML-voice-lead-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/aaron-seq/ML-voice-lead-analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Open in GitHub Codespaces](https://img.shields.io/badge/Codespaces-open-24292f?logo=github)](https://codespaces.new/aaron-seq/ML-voice-lead-analysis)

[Quick start](#quick-start) · [What it does](#what-it-does) · [Limitations](#limitations) · [Alternatives](#alternatives) · [Docs](#documentation) · [Contributing](#contributing)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/call-detail-dark.png">
  <img src="docs/images/call-detail.png" alt="A scored call in the dashboard: what to do next, then the points behind the score with the words that earned them" width="820">
</picture>

</div>

Your calls are recorded and transcribed, and nobody has time to replay them.
CallSense reads each transcript and tells you how promising the lead is, which
objections went unanswered, and what to do next. It runs on your own machine and
uses no LLM. It never estimates a chance of closing, because nobody has checked the
score against real outcomes yet.

## Quick start

You need Python 3.11+, and Node 20.19+ for the dashboard. No account, database
server, model download or GPU.

**1. Install**

```bash
git clone https://github.com/aaron-seq/ML-voice-lead-analysis.git
cd ML-voice-lead-analysis
make setup
```

**2. Score an example call**

```bash
make demo
```

![Scoring a call in the terminal](docs/images/cli.gif)

**3. Open the dashboard**, with six example calls loaded

```bash
make api        # http://localhost:8000/api/v1/docs
make web        # in a second terminal: http://localhost:3000
```

<details>
<summary>Without <code>make</code>, on Windows, or with Docker</summary>

```bash
cd backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.cli.main analyse ../examples/transcripts/northwind-discovery.txt
python -m app.cli.main import ../examples/transcripts
uvicorn app.main:app
```

```bash
cd frontend && npm install && npm run dev
```

`docker compose up --build` starts the API, the dashboard and PostgreSQL. See
[DEPLOYMENT.md](docs/DEPLOYMENT.md).

</details>

If something fails, see [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## What it does

| | |
|---|---|
| **Lead score** | 0–100, with the points for each part and the quotes that earned them |
| **Objections** | Seven types, marked answered or unanswered, with advice on how to respond |
| **Buying signals** | Budget, authority, need, timeline and more, by who said it |
| **Outcome and next actions** | Meeting booked, follow-up, rejected; what to do, by when, and why |
| **Conversation dynamics** | Talk time, interruptions, response delay and dead air, from timed transcripts |
| **Pipeline view** | Bands, common objections and risks across calls, with CSV export |

It reads AWS Transcribe and Whisper JSON, WebVTT, SRT and `Speaker: text`, and
works out the format from the content.

```bash
# From the command line. `pip install ./backend` adds this as `callsense`
cd backend && source .venv/bin/activate
python -m app.cli.main analyse call.vtt --json

# Over HTTP, storing nothing
curl -X POST localhost:8000/api/v1/calls/analyse \
     -H 'Content-Type: application/json' \
     -d '{"transcript": "Rep: Shall we look at it on Tuesday?\nProspect: Tuesday works. We have budget, and we need this by March."}'
```

## Limitations

> [!IMPORTANT]
> **The score has not been validated against conversions.** The weights follow
> common sales-qualification practice. Use them to decide what to read first, not as a
> probability. With your own outcomes, `python -m app.cli.main evaluate calls.csv`
> shows how well the score separates leads that converted
> ([#42](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/42)).

- **Transcripts only, no audio.** Use your dialer's export, AWS Transcribe or
  Whisper. Plain text has no timings, so it gets no conversation dynamics.
- **It needs to know who is speaking.** Whisper on its own does not say, which lowers
  scores and leaves out the dynamics. Add speaker labels with a tool such as
  [WhisperX](https://github.com/m-bain/whisperX).
- **English only.** Other languages parse, but their scores mean nothing.
- **It misses phrases it does not know**, so a good call can score low. It matches a
  word list, which you can read and extend.
- **Working out who the seller is can fail**, most often with three or more
  speakers. Label the speakers if you can.
- **The long-monologue penalty may be wrong for cold calls**
  ([#37](https://github.com/aaron-seq/ML-voice-lead-analysis/issues/37)).
- **Access is by static API key.** That suits one team behind a VPN. See
  [SECURITY.md](docs/SECURITY.md).

## Alternatives

| | CallSense | [Sales Coach](https://github.com/Yz613/Sales-Coach) | [Gong](https://www.gong.io) |
|---|---|---|---|
| Runs on your own machine | Yes | Yes | No |
| Scores without an LLM | Yes | Yes | Not stated |
| Can test its scores against your outcomes | Yes | Not stated | Not stated |
| Audio input | No | Yes | Yes |
| CRM write-back | No, CSV | HubSpot | Yes |

If you need audio or CRM sync today, use one of the others. The full comparison,
with sources, is in [PRODUCT.md](docs/PRODUCT.md).

## How it works

```mermaid
flowchart LR
    A[Transcript] --> B[Detect format<br/>and parse]
    B --> C[Work out<br/>who is selling]
    C --> D[Find signals, objections,<br/>sentiment, outcome]
    D --> E[Score with<br/>a fixed rubric]
    E --> F[(Database)]
    F --> G[API · dashboard · CSV]
```

The engine is plain Python with no I/O. The same transcript always gets the same
score, in a few milliseconds. [ARCHITECTURE.md](docs/ARCHITECTURE.md) has the
request sequence and the deployment layout.

<details>
<summary>Repository layout</summary>

```
backend/app/analysis/    the engine: parsing, word lists, scoring
backend/app/             API, command line, storage and database around it
backend/tests/           unit, integration and golden-transcript tests
frontend/                the Next.js dashboard
examples/transcripts/    six invented calls to try
docs/                    everything linked below
```

</details>

## Documentation

| Using it | Running it | Understanding it |
|---|---|---|
| [API](docs/API.md) | [Deployment](docs/DEPLOYMENT.md) | [Scoring](docs/SCORING.md) |
| [Configuration](docs/CONFIGURATION.md) | [Operations](docs/OPERATIONS.md) | [Architecture](docs/ARCHITECTURE.md) |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | [Security](docs/SECURITY.md) | [Decision records](docs/adr/README.md) |
| [Changelog](CHANGELOG.md) | [Roadmap](docs/ROADMAP.md) | [Sentiment model](docs/ML.md) |

## Contributing

The most useful contribution is a phrase your team hears that CallSense misses. It
takes one line in [`lexicons.py`](backend/app/analysis/lexicons.py) and a test.
[CONTRIBUTING.md](CONTRIBUTING.md) shows how, and
[good first issues](https://github.com/aaron-seq/ML-voice-lead-analysis/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
has others.

If CallSense is useful to you, a star helps other people find it.

[MIT licensed](LICENSE).
