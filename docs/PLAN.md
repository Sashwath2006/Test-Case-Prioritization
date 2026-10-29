# Plan

Local copy of the "Cost-Aware TCP: Implementation Plan" doc, for agents that cannot open it. When the two differ, ask Sashwath which is current and update this file.

Scope: **MVP** = pipeline, 4 baselines, P + R + C, formula fusion, APFD / APFDc / TTFF, ablation (E2), budget curves (E4), per-project results (E6), JUnit XML adapter + pytest demo. **Stretch** (after Gate 3 only) = learned ranker + SHAP (E3), cold start (E5), GitHub Action, extra projects.

## Phases and gates

Tick tasks (`[x]`) as they are committed.

### Phase 1: Setup + data feasibility (18 and 24–25 Oct)

- [x] Repo scaffold, `schema.py`, `tests/test_schema.py`, `scripts/survey.py`
- [ ] Download RTPTorrent to `data/raw/rtptorrent/`; `make survey` → `results/phase1_survey.csv`
- [ ] Pick 3 projects (default: HikariCP for dev, okhttp, DSpace) → `configs/projects.yaml`
- [ ] `ingest/rtptorrent.py::build_tables`: both CSVs → `test_runs` + `jobs` (with `seq`)
- [ ] `ingest/git_diffs.py::numstat`: commit exists, first parent, `git diff --numstat -M`, cache to `data/interim/<project>_diffs.parquet`
- [ ] Write `data/processed/<project>/{jobs,test_runs}.parquet` for the 3 projects; `validate_pair` passes
- [ ] Check `seq` vs commit dates on 50 sampled jobs
- [ ] `scripts/join_report.py` → `results/phase1_join_report.md`

**Gate 1** (per project): commits found in repo ≥ 95% of jobs · jobs with a diff ≥ 70% · failing jobs ≥ 100 · median test cases per job ≥ 20 · durations > 0 s ≥ 80% · duration spread p90/p10 > 5× · `seq` unique and ≥ 90% in commit-date order.
Fallbacks: missing commits → `git fetch --all` + `refs/pull/*`, else swap project · few diffs → `--unshallow`, root commits vs empty tree · few failures → swap in sling or jcabi-github · slow ingest → one `git log --numstat --format=%H` pass per repo.

### Phase 2: Evaluation harness + baselines (31 Oct–1 Nov, 7–8 Nov)

- [ ] `eval/metrics.py`: APFD, APFDc, TTFF, recall at 10/25/50% of suite time; unit tests on 2 hand-worked examples
- [ ] `eval/harness.py`: 60/10/30 split by `seq`; run any ranker over the test jobs (only jobs with `has_failure`)
- [ ] Baselines: original order (`orig_index`), random (mean of 10 seeds), shortest-first, recently-failed (α = 0.8)
- [ ] Recently-failed APFD within a few points of the paper (HikariCP 69.0%, okhttp 79.5%, DSpace 80.9%)
- [ ] `features/history.py` + `tests/test_no_leakage.py`
- [ ] `models/failure_model.py`: XGBoost P(fail), rolling retrain every 50 jobs, `scale_pos_weight`
- [ ] E1 → `results/e1_baselines.csv`

**Gate 2:** P-only XGBoost beats random on APFD on all 3 projects.

### Phase 3: Core method (14–15 Nov, 21–22 Nov)

- [ ] `features/change.py`: co-failure relevance (share of past jobs touching any changed file in which the test failed, smoothed), name match from `configs/naming/java.yaml`, shared package depth
- [ ] Cold-start fallback: no history → name/package relevance + neutral P prior
- [ ] `features/cost.py`: mean duration, median of last 5 runs, variance
- [ ] `fusion/engine.py`: score = α log P + β log(ε + R) − γ log C; tune α, β, γ on validation
- [ ] E2 ablation (P, P+R, P+C, P+R+C) with Wilcoxon signed-rank + Vargha-Delaney A12 → `results/e2_ablation.csv`

**Gate 3:** E2 complete on 3 projects. Sashwath decides go / no-go on stretch work.

### Phase 4: Stronger evaluation + portability (28–29 Nov, 5–6 Dec)

- [ ] E4 budget curves → `results/e4_budget.csv` + figure
- [ ] E6 per-project table → `results/e6_projects.csv`
- [ ] `ingest/junit_xml.py` + `configs/naming/python.yaml`; `plugins/pytest_tcp` reorders collected tests (`pytest_collection_modifyitems`); demo on a small Python repo in `demo/`
- [ ] `explain/explain.py` + `tcp rank --build <id>`: one line per test, e.g. "rank 3: 62% fail risk, co-failed with 2 changed files, 4 s"
- [ ] Stretch: E3 (`models/ranker.py`, `rank:pairwise`, SHAP), E5 cold start, GitHub Action

**Gate 4 (Sun 6 Dec): feature freeze.** After this, only bug fixes, figures and the report.

### Phase 5: Write-up (12–13, 19–20, 26–27 Dec)

- [ ] Report figures built from `results/*.csv` into `report/figures/`
- [ ] README with `make reproduce`; pinned dependencies; results CSVs committed
- [ ] Submit Sun 27 Dec

## Metrics

n tests, m failures, TF_i = position of the first test revealing failure i, t_j = duration of test j.

- APFD = 1 − (Σ TF_i) / (n·m) + 1 / (2n)
- APFDc = Σ_i (Σ_{j=TF_i..n} t_j − ½ t_{TF_i}) / (m · Σ_j t_j)
- TTFF = seconds until the first failing test finishes
- Budget recall at x% = share of failing tests that finish within x% of the suite's total time

A failure = a failing test class in that job.

## Experiments

| # | Question | Output |
| --- | --- | --- |
| E1 | Does ML beat simple orderings? | baselines × APFD/APFDc/TTFF |
| E2 | What does each signal add? | P → P+R → P+C → P+R+C, p-values, A12 |
| E3 (stretch) | Does the formula match a learned ranker? | table + SHAP plot |
| E4 | How much is caught on a tight budget? | recall at 10/25/50% per method |
| E5 (stretch) | Does it hold for new tests? | APFD on jobs with history-less tests |
| E6 | Does it generalise across projects? | per-project table |

## Cut list (in order, when a gate slips more than one weekend)

1. GitHub Action (keep the pytest demo and CLI explanations)
2. E5
3. E3 (keep the formula)
4. Third project (keep 2)

Never cut: the temporal split, the baselines, E2, E4.
