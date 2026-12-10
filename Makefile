PY ?= python
RAW ?= data/raw/rtptorrent

.PHONY: help setup test lint format clean survey data experiments figures reproduce

help:  ## list the targets
	@grep -E '^[a-z]+:.*## ' Makefile | sed 's/:.*## /\t/'

setup:  ## install the package and dev tools into the active environment
	$(PY) -m pip install -e ".[dev]"

test:  ## run the unit tests
	$(PY) -m pytest -q

lint:  ## check style and common bugs
	$(PY) -m ruff check src tests scripts experiments
	$(PY) -m ruff format --check src tests scripts experiments

format:  ## fix import order and formatting
	$(PY) -m ruff check --fix src tests scripts experiments
	$(PY) -m ruff format src tests scripts experiments

clean:  ## remove caches and build leftovers (never touches data/ or results/)
	find src tests scripts experiments -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache src/*.egg-info build dist

survey:  ## rank RTPTorrent projects against the Gate 1 criteria
	$(PY) scripts/survey.py --raw $(RAW) --out results/phase1_survey.csv

data:  ## build data/processed/<project>/ from unpacked RTPTorrent files
	$(PY) scripts/build_data.py

experiments:  ## run E1 -> E2 -> E4 -> E6 -> E7 into results/
	$(PY) experiments/e1_baselines.py
	$(PY) experiments/e2_ablation.py
	$(PY) experiments/e4_budget.py
	$(PY) experiments/e6_projects.py
	$(PY) experiments/e7_cost.py

figures:  ## build report figures from results/
	$(PY) experiments/make_figures.py

reproduce: data experiments figures  ## data, experiments, and figures end to end
