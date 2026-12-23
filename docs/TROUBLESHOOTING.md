# Troubleshooting

## Installation

**`No module named 'app'` or `'pydantic_settings'`.**
Commands run from `backend/` with the virtual environment active:
`cd backend && source .venv/bin/activate`.

**Port 8000 or 3000 is in use.**
Move both, so that the dashboard finds the API and the API allows the dashboard. In
two terminals:

```bash
cd backend && source .venv/bin/activate
CORS_ORIGINS=http://localhost:3001 python -m app.cli.main serve --port 8001
```

```bash
cd frontend && NEXT_PUBLIC_API_URL=http://localhost:8001 npm run dev -- -p 3001
```

**Old instructions mention spaCy / `en_core_web_md`.**
No longer needed. The engine is pure Python. If a stale guide tells you to
download a spaCy model, ignore it.

## Analysis

**"Speaker roles could not be inferred" warning.**
The transcript is undiarised. Signals are attributed conservatively and
engagement is scored neutrally, so scores are less reliable. Supply speaker
labels (`Rep: …` / `Prospect: …`) for a materially better analysis.

**Everything scores low.**
Usually undiarised input, very short transcripts, or prospects who phrase things in
ways the word list does not know. Check
`analysis.metadata.warnings` and `lead_score.confidence` — low confidence means
the score rests on thin evidence. Verify with:

```bash
python -m app.cli.main analyse your-call.txt
```

The breakdown shows exactly which components scored zero.

**A phrase my team uses is not detected.**
Expected — the lexicons favour precision. Add it to
`backend/app/analysis/lexicons.py` with a test. See [SCORING.md](SCORING.md).

**Scores changed after an upgrade.**
The engine version changed. Every analysis records `metadata.engine_version`.
Re-analyse stored calls to make them comparable:

```bash
curl -X POST localhost:8000/api/v1/calls/<id>/reanalyse
```

**`empty_transcript` on a file that has content.**
Everything was removed as transcription artifacts — a file of only
`[inaudible]` markers and filler words cleans to nothing.

**`unsupported_format` on a JSON file.**
The shape was not recognised. `context.top_level_keys` in the error lists what
was found. Supported: AWS Transcribe, Whisper, `{"segments": [...]}`,
`{"turns": [...]}`, `{"transcript": "..."}`.

## API

**Connection refused from the dashboard.**
The API is not running, or `NEXT_PUBLIC_API_URL` points elsewhere. Check
`curl localhost:8000/health/ready`. Note that `NEXT_PUBLIC_*` values are baked
in **at build time** — changing one requires a rebuild, not a restart.

**CORS errors in the browser.**
Add the dashboard's exact origin to `CORS_ORIGINS`. Wildcards like
`https://*.vercel.app` do **not** work — Starlette has no glob support. Use
`CORS_ORIGIN_REGEX`.

**401 with a key that should work.**
Send the key alone, without `:role`, in `X-API-Key`. The dashboard's key is
`NEXT_PUBLIC_API_KEY`, which also needs a rebuild to change.

**503 from `/health/ready`.**
A dependency is down. The response body names the component; the log says why.

## Database

**500s with `no such table: calls` in the log.**
The SQLite file was deleted while the server was running. Tables are created at
startup, so restart it. Until then some responses can still show the old data.

**`No module named 'asyncpg'` or `'psycopg'`, or `Can't load plugin`.**
Install the driver: `pip install -r requirements-postgres.txt`. The URL must
start with `postgresql+asyncpg://`, not `postgres://` or `postgresql://`.

## Frontend

**`next lint` says "Invalid project directory provided, no such directory: .../lint".**
`next lint` was removed in Next 16. Linting runs `eslint .` against
`eslint.config.mjs`. Use `npm run lint`.

**Build fails on a missing module.**
Run `npm ci` from `frontend/`. If it persists, `rm -rf node_modules .next` and
reinstall.

**Type errors after changing the API.**
`frontend/src/lib/types.ts` mirrors the backend contract by hand; update it too.
`backend/tests/integration/test_contract.py` does not read that file: it checks
the API against its own list of the fields the dashboard uses.

## Getting help

Include the `request_id` from the error response or the `X-Request-ID` header.
It correlates to every server log line for that request.
