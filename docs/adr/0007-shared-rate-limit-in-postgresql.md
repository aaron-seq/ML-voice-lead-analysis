# ADR 0007 — Share the rate limit through PostgreSQL

**Status:** Accepted

## Context

`RATE_LIMIT_PER_MINUTE` was enforced inside each process, so 4 workers admitted
4 times the limit (issue #41).

## Decision

`RATE_LIMIT_BACKEND=postgres` keeps one rolling 60-second window per key in the
database the service already has. `memory` stays the default.

| Rejected | Because |
|---|---|
| Redis | Another service to run and secure, for one small table |
| Only documenting it | The limit still changes with the number of workers |
| A fixed window | Admits twice the limit across a boundary |

When the check fails or takes over 2 seconds, the worker uses its own in-process
limiter and logs a warning, at most once a minute.

- Failing open would remove the limit exactly when the database is struggling.
- Failing closed would refuse requests the service can still answer.
- Falling back admits at most N times the limit with N workers, which is what
  the default does all the time.

## Consequences

- Each authenticated request costs one or two more queries, about 0.5 ms on a
  local database, and each worker up to 3 more connections.
- The table is unlogged, so a database crash forgets the last minute.
- Metrics stay per worker. Scraping each worker solves that.

## Revisit if

The limiter becomes a measurable share of the database's load, or limits are
needed for callers who have not authenticated.
