# Operations

## Logs and metrics

Set `LOG_FORMAT=json` in production. Every line carries `request_id` and
`principal`, and an `X-Request-ID` from your proxy is kept. Health checks and
`/metrics` are not logged.

`/metrics` serves Prometheus metrics. `METRICS_ENABLED=false` turns it into a 404.

| Metric | Type | Labels |
|---|---|---|
| `callsense_http_requests_total` | counter | `method`, `route`, `status` |
| `callsense_http_request_duration_seconds` | histogram | `method`, `route` |
| `callsense_analyses_total` | counter | `band`, `outcome` |
| `callsense_analysis_duration_seconds` | histogram | — |
| `callsense_ingestion_failures_total` | counter | `reason` |
| `callsense_conversation_dynamics_total` | counter | `available` |
| `callsense_uptime_seconds` | gauge | — |

- **They are counted per worker process.** Scrape each worker as its own target,
  or one scrape of four workers sees about a quarter of the traffic.
- `route` is the template without the API prefix (`/calls/{call_id}`), so the number
  of series does not grow with the number of calls. It is `unmatched` when no route
  fits.
- A series appears once something is recorded in it. Until then
  `rate(callsense_analyses_total[5m])` returns no data, not 0. Use `up` to tell a
  quiet worker from a broken scrape.
- `callsense_conversation_dynamics_total{available="false"}` counts transcripts
  without timings. If that is most of them, switch the export to WebVTT, SRT or AWS
  Transcribe JSON. See [SCORING.md](SCORING.md#conversation-dynamics).

A useful starting alert set:

```promql
# Error rate above 5% over 5 minutes
sum(rate(callsense_http_requests_total{status=~"5.."}[5m]))
  / sum(rate(callsense_http_requests_total[5m])) > 0.05

# Ingestion keeps failing, usually because of a bad transcript export
sum(rate(callsense_ingestion_failures_total[15m])) > 0.1

# p95 request latency above half a second
histogram_quantile(0.95,
  sum(rate(callsense_http_request_duration_seconds_bucket[5m])) by (le)) > 0.5

# Most transcripts arrive without timings, so there are no dynamics
sum(rate(callsense_conversation_dynamics_total{available="false"}[1h]))
  / sum(rate(callsense_conversation_dynamics_total[1h])) > 0.8
```

**Audit.** `GET /api/v1/audit` (admin only) lists who ingested, re-analysed,
edited, deleted or exported what, and when. Failed ingests and re-analyses are
included. Entries name a call by its id. Those written before 1.0.0 also hold the
title of the call.

## Common tasks

**Bulk import**

```bash
python -m app.cli.main import /path/to/transcripts --owner alice
```

**Re-analyse after a scoring change**

```bash
API=http://localhost:8000/api/v1 KEY=cs_your_analyst_key
call() { curl -fsS --retry 5 -H "X-API-Key: $KEY" "$@"; }  # waits out a 429

page=1
while ids=$(call "$API/calls?page_size=100&page=$page" | jq -r '.items[].id')
      [ -n "$ids" ]; do
  for id in $ids; do
    call -o /dev/null -X POST "$API/calls/$id/reanalyse" || echo "failed: $id"
  done
  page=$((page + 1))
done
```

**Backup**

SQLite: copy `data/callsense.db` plus `data/blobs/`.
Postgres: `pg_dump` plus the object-storage bucket. The database holds every
analysis; blob storage holds the raw transcripts they were derived from.

## Schema changes

Tables are created at startup. There is no migration tool yet: only one change has
needed one so far, and startup makes it.

PostgreSQL databases from earlier versions have a foreign key that blanks the call
id in the audit log when a call is deleted. If the log says startup could not
remove it, run this as the owner of the table:

```sql
ALTER TABLE audit_events DROP CONSTRAINT IF EXISTS audit_events_call_id_fkey;
```

## Capacity

Measured on one core with `pytest tests/test_benchmarks.py -s`; your numbers will
differ.

| | |
|---|---|
| 40-turn call (396 words) | 3 to 4 ms |
| One thread, sustained | about 290 calls a second |

That is the engine alone. Importing also writes to the database and to storage:
300 calls took about 6 seconds, so 100,000 take roughly half an hour. A 10 MB
transcript takes around 20 seconds.

| Scale | Setup |
|---|---|
| Under 1,000 calls | SQLite and local files, one process |
| 1,000–50,000 | PostgreSQL and S3, 2–4 workers |
| More | Expect the objection and signal counts to slow down, because they read every analysis. A normalised table is on the [roadmap](ROADMAP.md) |

## Failure modes

| Symptom | Cause | Action |
|---|---|---|
| `/health/ready` 503, `database` not ok | It cannot be reached | The log has the reason. Only `/calls/analyse` works until it is back |
| 500s, and `too many clients` in the log | Each worker opens up to 30 connections, 33 with the shared rate limit | Raise `max_connections` in PostgreSQL, or run fewer workers |
| `/health/ready` 503, `storage` not ok | Disk full or S3 denied | The log has the reason. Uploads fail; existing analyses can still be read |
| Calls stuck in `pending` | The server stopped during the upload | Re-analyse the call. If that fails, the transcript was not stored: delete the call and upload it again |
| Calls stuck in `failed` | Unparseable transcripts | `error` on the record explains why; the raw blob is retained for re-analysis |
| Rising 429s | Rate limit reached | Raise `RATE_LIMIT_PER_MINUTE` |
| `Shared rate limit unavailable` in the log | The limiter's database check failed or took over 2 s | Each worker limits on its own until it recovers |
| `/metrics` returns 404 | `METRICS_ENABLED=false` | Intended behaviour; set it to `true` |
| Metrics totals look low | Per-worker counters | Scrape each worker, or expect `total / workers` |
