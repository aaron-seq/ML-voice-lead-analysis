# Shortcuts for the commands documented in README.md and CONTRIBUTING.md.
# Run `make` to list them. Needs Python 3.11+ and, for the dashboard, Node 20.19+.

PYTHON ?= python3
VENV   := backend/.venv
BIN    := $(CURDIR)/$(VENV)/bin

.DEFAULT_GOAL := help
.PHONY: help setup demo api web check check-backend check-frontend

help: ## List the available commands
	@awk -F':.*## ' '/^[a-z-]+:.*## /{printf "  make %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install backend and dashboard dependencies
	$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "CallSense needs Python 3.11 or newer; try: make setup PYTHON=python3.11")'
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --quiet -r backend/requirements-dev.txt
	cd frontend && npm ci

demo: ## Analyse one example call in the terminal
	cd backend && $(BIN)/python -m app.cli.main analyse ../examples/transcripts/northwind-discovery.txt

api: ## Serve the API on :8000, with the example calls on first run
	@test -f data/callsense.db || (cd backend && $(BIN)/python -m app.cli.main import ../examples/transcripts)
	cd backend && $(BIN)/uvicorn app.main:app --reload

web: ## Serve the dashboard on :3000 (run `make api` in another terminal)
	cd frontend && npm run dev

check: check-backend check-frontend ## Run what CI runs before a pull request

check-backend:
	cd backend && $(BIN)/ruff check app tests
	cd backend && $(BIN)/mypy app
	cd backend && $(BIN)/pytest

check-frontend:
	cd frontend && npm run lint
	cd frontend && npm run type-check
	cd frontend && npm run build
