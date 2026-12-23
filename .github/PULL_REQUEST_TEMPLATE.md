## What and why

<!-- The problem, then the change. Use "Closes #N" only if this fully meets the issue's done-when; otherwise "Refs #N". -->

## How it was checked

<!-- Commands you ran and what they showed. A failing check you know about is fine if you say so. -->

- [ ] `make check` passes
- [ ] New behaviour has a test that fails without the change
- [ ] If a score, band or finding can change: `ENGINE_VERSION` is bumped, `pytest tests/golden --update-golden` was run, and each golden movement is explained above
- [ ] If the dashboard reads a new field: it is listed in `UI_CONTRACT` in `backend/tests/integration/test_contract.py`
- [ ] Docs match the new behaviour, and no real customer data is included

## Risk and limits

<!-- What could break, what this does not do, how to undo it. -->
