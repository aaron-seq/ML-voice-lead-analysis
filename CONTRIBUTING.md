# Contributing

## Setup

You need Python 3.11+ and Node 20.19+.

```bash
git clone https://github.com/aaron-seq/ML-voice-lead-analysis.git
cd ML-voice-lead-analysis
make setup
make check
```

`make check` runs the lint, types, tests and dashboard build that CI runs. Without
`make`, the commands are in the [Makefile](Makefile). CI also runs these, from
`backend/` with the virtual environment active:

```bash
bandit -q -r app                        # static security analysis
pip-audit -r requirements.txt --strict  # known vulnerabilities
pytest tests/test_benchmarks.py -s      # performance figures
```

### PostgreSQL

Tests use a temporary SQLite file each. To run the integration suite on
PostgreSQL, use an empty database, because **every table is dropped** around each
test:

```bash
pip install -r requirements-postgres.txt
TEST_DATABASE_URL=postgresql+asyncpg://callsense:callsense@localhost:5432/callsense_test \
  pytest tests/integration
```

### Accessibility

CI checks the dashboard against WCAG 2.1 AA. With the API and dashboard running:

```bash
cd frontend
npx playwright install chromium
node scripts/a11y-audit.mjs
```

## Add a phrase

This is the most useful contribution. CallSense misses phrases it has never seen.

1. Confirm the miss, from `backend/` with the virtual environment active
   (`source .venv/bin/activate`): run `python -m app.cli.main analyse your-call.txt`.
   A component sits at `0.0` although the prospect said something that should count.
2. Add the phrase to `backend/app/analysis/lexicons.py`:

   ```python
   SignalType.BUDGET: [
       ("we have budget", 0.95),
       ("your new phrase", 0.80),
   ],
   ```

   | Weight | Meaning |
   |---|---|
   | 0.90–0.95 | Near-certain ("budget is approved", "next steps") |
   | 0.70–0.85 | Strong ("we need", "send me") |
   | 0.50–0.65 | Suggestive ("pricing", "timeline") |
   | 0.35–0.50 | Weak, context only |

3. Add a test to `tests/unit/test_analysis.py` and run `pytest`:

   ```python
   def test_money_set_aside_is_budget(engine):
       analysis = analyse(engine, "Prospect: Your new phrase for this.")
       assert SignalType.BUDGET in {s.type for s in analysis.signals}
   ```

   `TestLexiconHygiene` fails if the phrase is already under another signal type.

If the change moves a score, see below.

## Change a score

`tests/golden/` pins the band, outcome and score of every example transcript and
of the cases in `tests/golden/cases/`. When a change is meant to move them:

1. Bump `ENGINE_VERSION` in `backend/app/domain/models.py`, and say in the comment
   above it what changed.
2. Run `pytest tests/golden --update-golden`.
3. Commit `expected.json` with the change, so the diff shows which calls moved.

CI compares the scores with the base branch, so the version has to go up even if
`expected.json` was edited by hand. `GOLDEN_BASE=main pytest tests/golden` runs the
same check.

To pin a new behaviour, add a transcript named after it to `tests/golden/cases/`
and run the update. New cases need no version bump.

## Add a transcript format

Write a parser in `app/analysis/parsing.py` that returns a `Transcript`, call it
from `parse_transcript` and add a test to `tests/unit/test_parsing.py`. Detect the
format from its content, not the file extension: `.json` covers at least four
shapes.

## Rules

- **Do not mock the service layer.** Tests use the real engine, database and
  storage. An earlier suite mocked everything and passed while the product was
  broken.
- **Scoring does no I/O.** The same transcript always gets the same score.
- **Every finding carries evidence**: the quote that produced it.
- **Every setting does something.** Add the code that reads it in the same change.
- **A field the dashboard reads** goes in `UI_CONTRACT` in
  `tests/integration/test_contract.py`.
- **Comments say why**, not what the next line does.
- **Do not run `ruff format`.** `lexicons.py` is a hand-aligned table.
- **Say what does not work.** If something is partial, the docs say so.
- **Record a decision that was not obvious** as a short [ADR](docs/adr/README.md).

## Pull requests

Use conventional commit messages (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`)
and get CI green. Report security problems privately, as [SECURITY.md](docs/SECURITY.md#reporting-a-vulnerability)
describes.
