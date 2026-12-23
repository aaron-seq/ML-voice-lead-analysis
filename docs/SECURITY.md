# Security

## What is protected

| Control | How |
|---|---|
| Authentication | Static API keys, hashed in memory and compared in constant time |
| Authorisation | Three ordered roles: viewer < analyst < admin |
| Rate limiting | 120 requests a minute per key, over a rolling window, when authentication is on |
| Input | The key is checked before a request body is read; bodies are bounded; every field is validated |
| SQL injection | Parameterised queries; sorting is restricted to a list of columns |
| Path traversal | Blob keys are made on the server from the call id and checked against the storage root |
| Browser | CSP, `X-Frame-Options`, nosniff and referrer policy, HSTS in production; an explicit list of origins, with `*` refused in production |
| Spreadsheets | The CSV export marks text that would run as a formula |
| Secrets | AWS credentials come only from the provider chain. API keys are never logged |
| Errors | Internal messages go to the log with a request id, never to a client |
| Audit | Ingest and re-analysis (failed ones too), edit, delete and export, with who and when |
| Dependencies | `pip-audit`, `npm audit` and `bandit` fail the build |

## What is not

Read this before deploying.

- **An API key is not a person.** There is no login and no rotation workflow. That
  is adequate for one team behind a VPN, not for several customers.
- **The dashboard's key is public to its users.** Next.js compiles
  `NEXT_PUBLIC_API_KEY` into the page. Use a viewer or analyst key, never an admin
  key, or put your own login in front.
- **Rate limits are per process by default**, so N workers allow N times the limit.
  `RATE_LIMIT_BACKEND=postgres`
  [shares one](adr/0007-shared-rate-limit-in-postgresql.md).
- **Failed logins are not throttled.** Generated keys have 256 random bits, so
  guessing one is not practical.
- **Nothing is redacted.** A card number read out on a call is stored as it is.
- **Nothing expires.** Calls stay until an admin deletes them.
- **Encryption at rest is your database's and object store's job.** S3 writes ask
  for SSE-S3. SQLite files are not encrypted.
- **`/metrics` and the health endpoints need no key.** They show counters,
  latencies, the version and whether each dependency is up. Restrict them at your
  proxy if that matters to you.

## Production checklist

```bash
ENVIRONMENT=production          # forces auth on, disables docs, enables HSTS
API_KEYS="<generated key>:admin"
CORS_ORIGINS=https://calls.yourcompany.com
DATABASE_URL=postgresql+asyncpg://...
STORAGE_BACKEND=s3
S3_BUCKET=your-bucket
LOG_FORMAT=json
```

- [ ] Terminate TLS at a reverse proxy; never expose the app directly
- [ ] Run as a non-root user (the provided Dockerfile does)
- [ ] Restrict the S3 bucket to the instance role; block public access
- [ ] Point liveness at `/health/live` and readiness at `/health/ready`
- [ ] Ship JSON logs somewhere durable — they are the audit trail's companion
- [ ] Back up the database; it holds every analysis
- [ ] Decide and document a retention period for stored conversations

## Reporting a vulnerability

Email <aaronsequeira12@gmail.com> rather than opening a public issue.
