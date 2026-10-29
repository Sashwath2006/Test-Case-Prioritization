# Cost-Aware Test Case Prioritization for CI

Final year project: rank CI tests by failure probability, code-change relevance and execution cost, and evaluate with APFD, APFDc and time to first failure on RTPTorrent.

Plan: see the "Cost-Aware TCP: Implementation Plan" doc (main tab + Phase 1 tab).

## Setup (once, on your Mac)

```bash
cd "College Project/tcp"
python3.11 -m venv .venv
source .venv/bin/activate
make setup          # pip install -e ".[dev]"
make test           # should print: 6 passed
git init && git add . && git commit -m "Project scaffold"
```

## Phase 1, today

1. Download RTPTorrent from Zenodo (record 3712290, cited in the RTPTorrent paper) and unpack it so it looks like:

   ```
   data/raw/rtptorrent/
     HikariCP/HikariCP.csv
     HikariCP/built_commits.csv
     ...
     repo/HikariCP/      (Git repository)
   ```

2. Run the survey:

   ```bash
   make survey
   ```

   It writes `results/phase1_survey.csv`, sorted by failing jobs. `meets_criteria` is true when a project has at least 100 failing jobs, a median of at least 20 test cases per job, a duration spread (p90/p10) above 5x, and both `built_commits.csv` and the repo present.

   If it stops with a `columns [...] not found` error, the real column names differ from the paper. Add the real name to `ALIASES` in `src/tcp/ingest/rtptorrent.py` and run it again.

3. Update `configs/projects.yaml` with the 3 projects you pick.

## Layout

```
configs/      projects.yaml, naming rules per language, experiment configs
data/         raw/ interim/ processed/ (git-ignored)
src/tcp/
  ingest/     schema.py (common tables), rtptorrent.py, git_diffs.py, junit_xml.py
  features/   history.py, change.py, cost.py
  models/     failure_model.py, ranker.py
  fusion/     engine.py
  eval/       metrics.py, budget.py, harness.py, stats.py
  explain/    explain.py
  cli.py      tcp rank --build <id>
plugins/      pytest_tcp (W7)
scripts/      survey.py, join_report.py (Sun 25 Oct)
experiments/  e1..e6 (Phase 2 onwards)
results/      CSVs written by scripts and experiments
tests/        test_schema.py, test_rtptorrent.py
```

## Status

| Part | State |
| --- | --- |
| `ingest/schema.py` | Done, tested |
| `ingest/rtptorrent.py` | Column aliases and verdict/duration rules done, tested; `build_tables` is Sat 24 Oct |
| `ingest/git_diffs.py` | Helpers done; `numstat` is Sat 24 Oct |
| `scripts/survey.py` | Done, checked on a fake dataset |
| Everything else | Placeholder files with the week they are due |
