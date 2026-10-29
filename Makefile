PY ?= python
RAW ?= data/raw/rtptorrent

.PHONY: setup test survey data experiments reproduce

setup:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

survey:
	$(PY) scripts/survey.py --raw $(RAW) --out results/phase1_survey.csv

data:
	@echo "Phase 1, Sat 24 Oct: ingest/rtptorrent.py + ingest/git_diffs.py"

experiments:
	@echo "Phase 2 onwards"

reproduce: data experiments
