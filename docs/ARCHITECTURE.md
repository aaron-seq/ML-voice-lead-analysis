# Architecture

How the pieces fit. Why they are this way is in the
[decision records](adr/README.md).

## Components

```
backend/app/
├── domain/models.py       The contract. Every layer speaks these types.
├── analysis/              No framework, no database. Only model loading and
│   │                      `evaluation.py` read files.
│   ├── parsing.py         Any transcript format → Transcript
│   ├── diarization.py     Which speaker is the rep?
│   ├── lexicons.py        Sales vocabulary, as reviewable data
│   ├── text.py            Tokenisation and the phrase matcher
│   ├── sentiment.py       Lexicon analyzer (transformer optional)
│   ├── signals.py         Buying signals and objections, with evidence
│   ├── outcome.py         Outcome, summary, next actions, talk metrics
│   ├── opt_out.py         Requests not to be contacted
│   ├── dynamics.py        Conversation dynamics from segment timings
│   ├── scoring.py         The weighted rubric
│   ├── engine.py          The one public entry point
│   └── evaluation.py      Checks the rubric against labelled outcomes
├── ml/                    Trains the optional sentiment model
├── db/                    SQLAlchemy models, session, repository
├── storage/               Blob storage: local filesystem or S3
├── services/ingestion.py  The single write path
├── api/                   Routers, schemas, dependencies, middleware
├── cli/main.py            Same engine, terminal interface
└── main.py                Application factory
```

## What happens on an upload

The raw transcript is stored before analysis runs, so a parse failure leaves an
upload that can be retried.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant M as Middleware
    participant R as Router
    participant I as IngestionService
    participant B as Blob store
    participant E as Engine
    participant D as Database

    C->>M: POST /api/v1/calls/upload
    M->>R: request id, body size limit
    R->>R: check API key, read body, check role and rate limit
    R->>I: ingest(content, title, principal)
    I->>D: INSERT call (pending), COMMIT
    I->>B: put transcripts/{id}
    I->>E: analyse_text(raw), in a worker thread
    alt transcript is usable
        E-->>I: Transcript + CallAnalysis
        I->>B: put parsed/{id}
        I->>D: analysis, indexed facts, audit entry, COMMIT
        R-->>C: 201 + full analysis
    else transcript is unusable
        E-->>I: domain error
        I->>D: status=failed, reason, audit entry, COMMIT
        R-->>C: 4xx {code, message, request_id}
    end
```

## Where the data lives

```mermaid
flowchart LR
    T[Raw transcript] --> BR[(blob: transcripts/id)]
    T --> PARSE[parse + infer roles]
    PARSE --> PT[(blob: parsed/id)]
    PARSE --> AN[analyse]
    AN --> AJ[(db: calls.analysis_json)]
    AN --> DEN[(db: indexed facts<br/>band · score · outcome<br/>sentiment · created_at · owner)]
    DEN --> LIST[list, filter, sort,<br/>SQL aggregates]
    AJ --> DETAIL[call detail,<br/>objection and signal counts]
    PT --> TURNS[transcript view]
```

Lists and most analytics read only the indexed columns. The full analysis is
loaded for a single call.

## Deployment

```mermaid
flowchart LR
    UI[Dashboard<br/>in the browser] -->|X-API-Key| P[Reverse proxy<br/>TLS]
    P --> A[API workers]
    A --> DB[(PostgreSQL<br/>or SQLite)]
    A --> BL[(Files or S3)]
    PROM[Prometheus] -.->|/metrics| A
    A -.-> LOG[JSON logs]
```

Metrics are counted per worker, so Prometheus should scrape each worker as its own
target. Rate limits are per worker too, unless `RATE_LIMIT_BACKEND=postgres`.

At most two transcripts are analysed at once in each worker. They run in threads,
so other requests are still answered.

## Rules the code relies on

- **Evidence is required.** Every signal, objection and outcome carries the
  quote, the speaker and the phrase that matched. Summaries are extracted, never
  generated, because a rep will act on what they say.
- **Who said it matters.** Signals count fully from the prospect, 0.7 when the
  role is unknown and 0.35 from the rep. Objections from the rep count 0.15.
  Negated phrases do not match.
- **Confidence is separate from the score.** A voicemail with one lucky phrase
  can score well, so the thin evidence is reported next to the score instead of
  being folded into it.
- **Success means committed.** Writers commit before the response is sent.
- **Unexpected errors stay on the server.** They are logged with a traceback and
  returned as a generic 500 with a request id.
- **Metrics are labelled by route template**, not by path, which would create a
  time series per call.
- **Only S3 is stubbed in the backend tests.** They use the real engine, database
  and local storage, and `test_contract.py` checks that the fields the dashboard reads
  exist. The benchmarks assert how time scales, so a busy machine does not fail
  them.
