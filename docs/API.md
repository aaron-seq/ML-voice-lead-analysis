# API reference

Base URL `http://localhost:8000`, all endpoints under `/api/v1`.
Interactive docs (non-production): `/api/v1/docs`. OpenAPI: `/api/v1/openapi.json`.

## Authentication

Disabled by default (local development). When `AUTH_ENABLED=true`, send:

```
X-API-Key: cs_your_key_here
```

| Role | Can |
|---|---|
| `viewer` | Read calls and analytics |
| `analyst` | + upload, re-analyse, export |
| `admin` | + delete, full audit log |

Mint a key with `python -m app.cli.main keygen --role analyst`.

## Errors

Every error returns the same shape:

```json
{
  "code": "not_found",
  "message": "Call 'abc123' not found",
  "context": { "call_id": "abc123" },
  "request_id": "a1b2c3d4e5f6a7b8"
}
```

`context` may be empty or missing. `request_id` is also in the `X-Request-ID` response header and in every log line
for that request. Quote it in bug reports.

| Code | Status | Meaning |
|---|---|---|
| `validation_error` | 400 | A parameter was rejected |
| `empty_transcript` | 400 | Nothing usable after cleaning |
| `unsupported_format` | 400 | Content matched no known transcript dialect |
| `invalid_request` | 422 | Schema validation failed; `context.errors` lists fields |
| `unauthenticated` | 401 | Missing or invalid API key |
| `forbidden` | 403 | Role too low; `context` names the required role |
| `not_found` | 404 | No such call |
| `payload_too_large` | 413 | Transcript over `MAX_UPLOAD_BYTES`, or request body over that plus 1 MB |
| `rate_limited` | 429 | Budget exceeded; honour `Retry-After` |
| `http_404`, `http_405` | 404, 405 | No such path, or not with that method |
| `internal_error` | 500 | Unexpected failure. The log has the detail, under `request_id` |
| `storage_error` | 502 | Blob storage unreachable |

---

## Calls

### `GET /api/v1/calls`

Paginated, filterable list. Excludes the full analysis blob by design — use the
detail endpoint for that.

| Parameter | Type | Notes |
|---|---|---|
| `page` | int ≥ 1 | Default 1 |
| `page_size` | int 1–100 | Default 20 |
| `sort_by` | enum | `created_at`, `updated_at`, `lead_score`, `sentiment`, `duration_s`, `title`. Anything else is rejected. |
| `sort_desc` | bool | Default true |
| `search` | string | Case-insensitive substring of the title |
| `band` | repeatable | `hot`, `warm`, `cold`, `disqualified` |
| `status` | repeatable | `pending`, `completed`, `failed` |
| `outcome` | repeatable | See outcome labels below |
| `owner` | string | Exact match |
| `min_score`, `max_score` | 0–100 | |
| `created_after`, `created_before` | ISO 8601 | |

```bash
curl 'localhost:8000/api/v1/calls?band=hot&band=warm&min_score=60&sort_by=lead_score'
```

```json
{
  "items": [{
    "id": "a7b2a2c1641d46b2",
    "title": "Northwind — discovery",
    "created_at": "2026-07-29T06:30:58.160197Z",
    "status": "completed",
    "source_format": "diarized_text",
    "lead_score": 74.6,
    "lead_band": "hot",
    "outcome": "meeting_booked",
    "sentiment": 0.1486,
    "duration_s": 106.8,
    "word_count": 267,
    "owner": "alice",
    "tags": ["q3"],
    "error": null
  }],
  "pagination": {
    "page": 1, "page_size": 20, "total_items": 1,
    "total_pages": 1, "has_next": false, "has_previous": false
  }
}
```

### `POST /api/v1/calls`  *(analyst)*

Ingest a transcript supplied inline. Returns **201** with the full analysis.

```json
{ "title": "Acme — discovery", "transcript": "Rep: Hi...", "owner": "alice", "tags": ["q3"] }
```

#### Transcript formats

The format is detected from the content, not the file name.

| Format | Notes |
|---|---|
| Plain text | `Name: text`, or `Name 0:12` with the text on the lines below. A line that opens no turn continues the one above, so files wrapped at a fixed width are fine. Without speakers, the text is split into sentences. |
| WebVTT, SRT | Speakers from `<v Name>` or a leading `Name:`. Whisper's console output (`[00:00.000 --> 00:02.500] text`) works too. |
| AWS Transcribe JSON | With or without speaker labels |
| Whisper JSON, `{"segments": [...]}`, `{"turns": [...]}`, `{"messages": [...]}`, or a bare array | Items carry `text` or `content`, and optionally `speaker`, `role`, `start` and `end` in seconds |
| `{"utterances": [...]}` | As above. Whole-number timings that only make sense as milliseconds (AssemblyAI) are converted. |

- UTF-8, UTF-16 with a byte-order mark, and Windows-1252 are recognised.
- `role` may be `rep`, `agent`, `assistant`, `sales` or `seller` on one side and
  `prospect`, `customer`, `client`, `user`, `buyer` or `lead` on the other.
  A declared role is used as it is. For anything else, or no `role` at all, the
  speaker's side is inferred.
- A timing that is negative, not finite, or ends before it starts is treated as
  missing.
- Binary files, malformed JSON and unrecognised JSON shapes return
  `unsupported_format`.

### `POST /api/v1/calls/upload`  *(analyst)*

Multipart upload. Fields: `file` (required), `title`, `owner`, `tags`
(comma-separated). Title is derived from the filename when omitted.

```bash
curl -X POST localhost:8000/api/v1/calls/upload \
     -F file=@call.txt -F title='Acme — discovery' -F owner=alice
```

### `POST /api/v1/calls/analyse`  *(analyst)*

Analyse without storing anything in the database or blob storage.

```json
{ "transcript": "Rep: Hi...\nProspect: We have budget." }
```

Returns `{ "analysis": {...}, "transcript": {...} }`.

### `GET /api/v1/calls/{call_id}`

Full call with its analysis. Add `?include_transcript=true` for the parsed,
role-attributed turns.

#### `analysis.dynamics`

Conversation dynamics derived from segment timings. **Always present**, so a
client branches on `available` rather than on the key existing. When it is
`false`, the counts and `overtalk_seconds` are `0` and the other measurements are
`null`. Nothing is estimated from word counts.

```json
{
  "available": true,
  "unavailable_reason": null,
  "call_span_s": 220.6,
  "rep_talk_seconds": 68.5,
  "prospect_talk_seconds": 136.4,
  "rep_talk_time_ratio": 0.3343,
  "longest_rep_monologue_s": 12.6,
  "longest_prospect_turn_s": 33.3,
  "turn_count": 16,
  "interruptions_by_rep": 1,
  "interruptions_by_prospect": 0,
  "backchannels_by_rep": 0,
  "backchannels_by_prospect": 0,
  "overtalk_seconds": 5.7,
  "rep_speech_rate_wpm": 123.5,
  "prospect_speech_rate_wpm": 119.6,
  "rep_response_latency_s": 0.63,
  "prospect_response_latency_s": 2.2,
  "dead_air_ratio": 0.097,
  "prospect_share_by_third": [0.6319, 0.6967, 0.6706],
  "observations": ["Rep held only 33% of the talk time, ..."]
}
```

For an untimed transcript the block reports why:

```json
{
  "available": false,
  "unavailable_reason": "Transcript carries no usable segment timings. Export as WebVTT, SRT or AWS Transcribe JSON to get conversation dynamics.",
  "rep_talk_time_ratio": null
}
```

`interruptions_by_rep: 0` is a measurement, not missing data — render against
`available`, never truthiness. In an available block, a `null` talk ratio or
interruption count means it is
[uncertain who is on which side](SCORING.md#which-side-each-speaker-is-on).
Meanings and the scoring position of each field are in
[SCORING.md](SCORING.md#conversation-dynamics).

### `PATCH /api/v1/calls/{call_id}`  *(analyst)*

Update `title`, `owner` or `tags`. Does not re-run analysis.

### `POST /api/v1/calls/{call_id}/reanalyse`  *(analyst)*

Re-run the current engine over the stored transcript, for example
[after a scoring change](OPERATIONS.md#common-tasks). Returns the updated call.

### `DELETE /api/v1/calls/{call_id}`  *(admin)*

Permanently deletes the call and its stored transcript. Audited. **204** means both
are gone. **502** means the storage refused: the call is still there, so delete it
again.

---

## Analytics

### `GET /api/v1/analytics/pipeline`

`days` (1–365, default 30) sets the window for the frequency breakdowns. Totals
and band/outcome counts cover the whole dataset.

```json
{
  "total_calls": 5, "analysed_calls": 5, "failed_calls": 0,
  "avg_lead_score": 40.3, "avg_sentiment": 0.08,
  "band_breakdown": { "hot": 1, "warm": 2, "cold": 0, "disqualified": 2 },
  "outcome_breakdown": { "meeting_booked": 2, "not_interested": 1 },
  "top_objections": [{ "category": "authority", "count": 2, "unaddressed": 1 }],
  "top_signals": [{ "type": "need", "count": 4 }],
  "top_risks": [{ "risk": "no_decision_maker", "count": 4 }],
  "trend": [{ "date": "2026-07-29", "calls": 5, "avg_lead_score": 40.3 }]
}
```

**Known scaling limit:** objection/signal/risk frequencies are computed by
reading analysis JSON for calls in the window. Beyond roughly 10k calls this
should move to a normalised signals table — see [ROADMAP.md](ROADMAP.md).

### `GET /api/v1/export/calls.csv`  *(analyst)*

One row per call, flattened for a spreadsheet or CRM import. Accepts `band`,
`owner`, `min_score`, `created_after`. Audited. Text a spreadsheet would run as
a formula gets a `'` in front, also after a semicolon, tab or line break inside a cell.

Capped at 10,000 rows, newest first, because every row carries its full
analysis JSON. When the cap is hit the response sets `X-Export-Truncated: true`:
narrow the filters and export again.

### `GET /api/v1/audit`  *(admin)*

Recent audit events: ingest and re-analyse (failed ones included), edit, delete and
export. `limit` 1–500.

---

## System

| Endpoint | Purpose |
|---|---|
| `GET /health/live` | Liveness. Touches no dependencies. Use for restart probes. |
| `GET /health/ready`, `GET /health` | Readiness. Checks database and storage; **503** when one fails or does not answer within a few seconds, with the reason in the log. Use for load-balancer probes. |
| `GET /metrics` | [Prometheus metrics](OPERATIONS.md#logs-and-metrics). 404 when `METRICS_ENABLED=false`. |
| `GET /` | Service metadata |

None of these need a key. Do not probe liveness with readiness: an S3 blip should
not restart a pod.

---

## Reference values

**Lead bands** `hot` · `warm` · `cold` · `disqualified`

**Outcomes** `meeting_booked` · `follow_up_agreed` · `information_requested` ·
`not_interested` · `not_a_fit` · `gatekeeper_only` · `no_clear_outcome`

**Signal types** `budget` · `authority` · `need` · `timeline` · `urgency` ·
`competitor` · `enthusiasm` · `next_step` · `technical_fit` · `social_proof`

**Objection categories** `price` · `timing` · `authority` · `competitor` ·
`need` · `trust` · `complexity`

**Risk flags** `no_decision_maker` · `budget_unconfirmed` · `no_next_step` ·
`competitor_incumbent` · `low_engagement` · `rep_monologue` ·
`negative_sentiment_trend`

**Action priorities** `p0` (today) · `p1` (this week) · `p2` (backlog)
