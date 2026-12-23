# Configuration

The API and the command line read their settings from the environment, or from a
`.env` file in the working directory or its parent: the repository root when you run
from `backend/`. The parent's file wins where both set a value. The dashboard has
[its own](#frontend).
Defaults are chosen so a fresh clone runs with **no configuration at all**.

Settings are validated at startup. A misconfigured production deployment fails
immediately with a specific message rather than misbehaving later.

## Core

| Variable | Default | Notes |
|---|---|---|
| `ENVIRONMENT` | `local` | `local`, `test`, `staging`, `production` |
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Read by `callsense serve` only. `uvicorn` takes `--host` and `--port`, as the Dockerfile does. |
| `API_PREFIX` | `/api/v1` | |
| `LOG_LEVEL` | `INFO` | |
| `LOG_FORMAT` | `console` | Use `json` in production |
| `METRICS_ENABLED` | `true` | Serve Prometheus metrics at `/metrics`. `false` returns 404. |

Setting `ENVIRONMENT=production` also disables `/docs`, `/redoc` and
`/openapi.json`, enables HSTS, and **forces `AUTH_ENABLED=true`**.

## Database

| Variable | Default |
|---|---|
| `DATABASE_URL` | `sqlite+aiosqlite:///<repo>/data/callsense.db` |
| `DB_ECHO` | `false` |

PostgreSQL: `postgresql+asyncpg://user:pass@host:5432/callsense`
(`pip install -r requirements-postgres.txt`). Special characters in the password must
be percent-encoded: `@` as `%40`, `/` as `%2F`.

`<repo>/data` applies to a checkout and to `pip install -e`. A regular
`pip install ./backend` uses `./data` in the working directory.

## Storage

| Variable | Default | Notes |
|---|---|---|
| `STORAGE_BACKEND` | `local` | `local`, or `s3` with `requirements-s3.txt` |
| `STORAGE_LOCAL_PATH` | `<repo>/data/blobs` | |
| `S3_BUCKET` | — | Required when backend is `s3` |
| `S3_PREFIX` | `callsense/` | |
| `AWS_REGION` | `us-east-1` | |

S3 credentials come from the standard AWS provider chain (instance role,
environment, shared config). CallSense never accepts an access key as a setting,
so keys cannot be logged or persisted by accident. For another S3-compatible server,
set `AWS_ENDPOINT_URL`; it has to support SSE-S3 encryption.

## Security

| Variable | Default | Notes |
|---|---|---|
| `AUTH_ENABLED` | `false` | Forced true in staging/production |
| `API_KEYS` | — | Comma-separated `key:role` pairs |
| `RATE_LIMIT_BACKEND` | `memory` | `memory` limits per process, `postgres` across all workers |
| `RATE_LIMIT_PER_MINUTE` | `120` | Per API key, so it needs authentication on. `0` disables |
| `CORS_ORIGINS` | `http://localhost:3000,...` | `*` rejected in production |
| `CORS_ORIGIN_REGEX` | — | For dynamic origins such as preview deployments |
| `MAX_UPLOAD_BYTES` | `26214400` (25 MB) | |

There is deliberately **no `SECRET_KEY`**. Authentication compares API keys as
SHA-256 digests; nothing is signed or encrypted, so a signing secret would be a
setting that does nothing while forcing operators to manage it. See
[ADR 0005](adr/0005-no-signing-secret.md).

```bash
API_KEYS="cs_abc123...:admin,cs_def456...:viewer"
```

Starlette does not support glob patterns in `CORS_ORIGINS` — a value like
`https://*.vercel.app` silently matches nothing. Use `CORS_ORIGIN_REGEX`.

## Analysis engine

| Variable | Default | Notes |
|---|---|---|
| `ENABLE_TRAINED_SENTIMENT` | `false` | Requires `requirements-ml.txt` and `python -m app.cli.main train`. [Slightly worse on sales language](ML.md) |
| `ENABLE_TRANSFORMER_SENTIMENT` | `false` | Requires `torch` and `transformers`, which `requirements-ml.txt` leaves commented out (~2.5 GB). Ignored if the trained model loads |
| `TRANSFORMER_MODEL` | `cardiffnlp/twitter-roberta-base-sentiment-latest` | |

They apply to the API and the command line alike. If a model cannot load, as in
the Docker image, which has none of these packages, the engine logs a warning
and uses the lexicon analyzer.

## Frontend

Set these in `frontend/.env.local` or in the environment of the build. The root
`.env` reaches the dashboard only through Docker Compose. They are fixed when
the dashboard is built, and anyone using it can read the first two.

| Variable | Default | Notes |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | |
| `NEXT_PUBLIC_API_KEY` | — | |
| `API_PROXY_URL` | — | Makes the dashboard's server pass `/api` on to this address, for browsers that cannot reach the API. Needs an empty `NEXT_PUBLIC_API_URL`. The dev container uses it |

Never put an admin key here. Use a `viewer`/`analyst` key, or put the dashboard
behind your own SSO proxy.
