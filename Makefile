PY ?= python
RAW ?= data/raw/rtptorrent

.PHONY: help setup test lint format clean survey data experiments reproduce

help:  ## list the targets
	@grep -E '^[a-z]+:.*## ' Makefile | sed 's/:.*## /\t/'

setup:  ## install the package and dev tools into the active environment
	$(PY) -m pip install -e ".[dev]"

test:  ## run the unit tests
	$(PY) -m pytest -q

lint:  ## check style and common bugs
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

format:  ## fix import order and formatting
	$(PY) -m ruff check --fix src tests scripts
	$(PY) -m ruff format src tests scripts

clean:  ## remove caches and build leftovers (never touches data/ or results/)
	find src tests scripts -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache src/*.egg-info build dist

survey:  ## rank RTPTorrent projects against the Gate 1 criteria
	$(PY) scripts/survey.py --raw $(RAW) --out results/phase1_survey.csv

data:  ## build data/processed/<project>/ (Phase 1, not implemented yet)
	@echo "Not implemented yet: Phase 1 writes data/processed/<project>/{jobs,test_runs}.parquet (docs/PLAN.md)"

experiments:  ## run E1-E7 into results/ (Phase 2 onwards, not implemented yet)
	@echo "Not implemented yet: experiments start in Phase 2 (docs/PLAN.md)"

reproduce: data experiments  ## data + experiments end to end
