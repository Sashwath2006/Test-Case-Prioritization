# Plan

Revised Tue 8 Dec 2026, and updated again the same day after the architecture decisions (package split, project picks, language-neutral relevance, smaller cost layer). This version replaces the schedule and scope of the 18 Oct plan (the "Cost-Aware TCP: Implementation Plan" document, kept outside this repository); earlier versions of this file are in git history. The docx's component specs and rationale still hold where this file does not override them.

Why the re-plan: work paused on Thu 29 Oct in Phase 1, and the old plan's feature freeze (Sun 6 Dec) has passed. Background, status and open questions are in [`CONTEXT.md`](CONTEXT.md); code layout and design decisions in [`ARCHITECTURE.md`](ARCHITECTURE.md); the post-thesis product in [`PRODUCT.md`](PRODUCT.md).

**Assumptions:** submission on Sun 27 Dec 2026, and about 5 hours of work a day until then. With much less time, even the MVP does not fit: drop the cost report first.

## Scope

**MVP (must ship):** the pipeline on 2 RTPTorrent projects (okhttp and cloudify; HikariCP for development); 4 baselines (original order, random, shortest-first, recently-failed); P + R + C with formula fusion, where R is language-neutral (co-change and BM25, plus co-failure); APFD, APFDc, TTFF and budget recall; experiments E1, E2, E4 and E6; per-test explanations in `tcp rank --build <id>`, which is the demo.

**Cost report (after Gate 3 only):** E7: fail-fast savings; cost in runner-minutes, money and CO₂; net saving after the ranker's own overhead.

**Stretch (only if ahead after Gate 4; otherwise product v0.3 and report Ch 6):** E7a safe test selection with an adaptive conformal threshold; E7b exploration for skipped tests. Spec below.

**Cut on 8 Dec:** GitHub Action; E5 cold-start study (the cold-start fallback inside R stays); E3 learned ranker + SHAP; `ingest/junit_xml.py` and the pytest plugin demo (both move to product v0.1); the third project.

**Future work only (report Ch 6):** see "Ideas considered" in CONTEXT.md and the roadmap in PRODUCT.md.

## Phases and gates

Tick tasks (`[x]`) as they are committed. Paths are relative to `src/tcp/`.

### Phase 1: Data feasibility (finish Tue 8 – Thu 10 Dec)

- [x] Repo scaffold, `core/schema.py`, `tests/test_schema.py`, `scripts/survey.py`
- [x] `ingest/rtptorrent.py::build_tables`: both CSVs → `test_runs` + `jobs` (with `seq`)
- [x] `ingest/git_diffs.py::numstat`: commit exists, first parent, `git diff --numstat -M`, cache to `data/interim/<project>_diffs.parquet`
- [x] Package split into `core` / `ingest` / `integrations`; `tests/test_layers.py` guards the dependency rule (8 Dec)
- [ ] Finish the download: `bash scripts/fetch_rtptorrent.sh` resumes from 1.36 GB of 4.14 GB and checks MD5 and `unzip -t`. Unpack to `data/raw/rtptorrent/` (only the candidate projects, if the archive layout allows, to save disk)
- [ ] `make survey` → `results/phase1_survey.csv`
- [ ] Confirm the projects (planned: okhttp and cloudify for results, HikariCP for development; backup: titan) → `configs/projects.yaml`
- [ ] Write `data/processed/<project>/{jobs,test_runs}.parquet` for the chosen projects; `validate_pair` passes
- [ ] Check `seq` vs commit dates on 50 sampled jobs
- [ ] `scripts/join_report.py` → `results/phase1_join_report.md`
- [ ] `make test` green in the project's `.venv` after `make setup` (the CLI entry point moved; on 8 Dec one test failed under pandas 3 with NaN vs None, see CONTEXT.md)

**Gate 1** (per project): commits found in repo ≥ 95% of jobs · jobs with a diff ≥ 70% · failing jobs ≥ 100 · median test cases per job ≥ 20 · durations > 0 s ≥ 80% · duration spread p90/p10 > 5× · `seq` unique and ≥ 90% in commit-date order.
Fallbacks: missing commits → `git fetch --all` + `refs/pull/*`, else swap project · few diffs → `--unshallow`, root commits vs empty tree · few failures → swap in titan · slow ingest → one `git log --numstat --format=%H` pass per repo.
Known from the TCPFramework study (Chojnacki & Madeyski 2026): sling's repository is unavailable and jcabi-github has many missing commits or files, so neither is a backup; DSpace has too few failing jobs (about 24).

### Phase 2: Harness, baselines, failure model (Fri 11 – Tue 15 Dec)

- [x] `core/eval/metrics.py`: APFD, APFDc, TTFF, recall at 10/25/50% of suite time; unit tests on 2 hand-worked examples (8 Dec)
- [ ] `core/eval/harness.py`: 60/10/30 split by `seq`; run any ranker over the test jobs (only jobs with `has_failure`, and at least 6 test cases, as in the TCPFramework study)
- [ ] Baselines: original order (`orig_index`), random (mean of 10 seeds), shortest-first, recently-failed (α = 0.8)
- [ ] Recently-failed APFD within a few points of the paper (okhttp 79.5%, cloudify 91.2%, HikariCP 69.0%)
- [ ] `core/signals/history.py` + `tests/test_no_leakage.py`
- [ ] `core/models/failure_model.py`: XGBoost P(fail), rolling retrain every 50 jobs, `scale_pos_weight`
- [ ] E1 → `results/e1_baselines.csv`

**Gate 2:** P-only XGBoost beats random on APFD on both projects.

### Phase 3: Core method (Wed 16 – Fri 18 Dec)

- [ ] `core/signals/change.py`, language-neutral R:
  - co-change: how often each test file and the changed files were edited in the same past commits (from `git log`, smoothed)
  - BM25 between the diff text and each test class's source at that commit
  - co-failure relevance (share of past jobs touching any changed file in which the test failed, smoothed)
  - optional extra: name match from `configs/naming/java.yaml` and shared package depth
- [ ] Cold-start fallback: no history → co-change, BM25 and path relevance + neutral P prior
- [ ] `core/signals/cost.py`: mean duration, median of last 5 runs, variance
- [ ] `core/fusion/engine.py`: score = α log P + β log(ε + R) − γ log C; tune α, β, γ on validation
- [ ] E2 ablation (P, P+R, P+C, P+R+C) with Wilcoxon signed-rank + Vargha-Delaney A12 → `results/e2_ablation.csv`; also report which R components matter (language-neutral R vs name rules)

**Gate 3:** E2 complete on both projects. Sashwath decides go / no-go on the cost report.

### Phase 4: Results, demo, cost report (Sat 19 – Mon 21 Dec)

This is the tightest phase. If Gate 3 has not passed by Fri 18 Dec, skip the cost report and describe it in Ch 6.

- [ ] E4 budget curves → `results/e4_budget.csv` + figure
- [ ] E6 per-project table → `results/e6_projects.csv`
- [ ] `core/explain/explain.py` + `tcp rank --build <id>` (in `integrations/cli.py`): one line per test, e.g. "rank 3: 62% fail risk, co-changed with 2 changed files, 4 s"
- [ ] Cost report (E7):
  - [ ] `core/eval/budget.py`: fail-fast savings; money and CO₂ from `configs/cost.yaml` (rates with sources and a low–high range)
  - [ ] Overhead timing: feature computation, scoring, retraining amortised per job; net saving
  - [ ] E7 → `results/e7_cost.csv`

**Gate 4 (Mon 21 Dec): feature freeze.** After this, only bug fixes, figures and the report.

### Phase 5: Write-up (Tue 22 – Sun 27 Dec)

Writing starts before this phase: draft Ch 1 (introduction) and Ch 2 (literature review) in the evenings from 8 Dec, and Ch 3 (design, from ARCHITECTURE.md) during Phase 3.

- [ ] Report figures built from `results/*.csv` into `report/figures/`
- [ ] Ch 4 implementation, Ch 5 evaluation, Ch 6 discussion, threats to validity and future work (including the product roadmap)
- [ ] Abstract rewritten with the real numbers; SDG 9, plus SDG 12/13 backed by the CO₂ result
- [ ] Viva slides, about 12: problem, gap, design, E2, E4, E7, demo, limits
- [ ] README with `make reproduce`; pinned dependencies; results CSVs committed
- [ ] 3-minute recorded demo as a backup for the viva
- [ ] Proofread and submit Sun 27 Dec

## Metrics

n tests, m failures, TF_i = position of the first test revealing failure i, t_j = duration of test j.

- APFD = 1 − (Σ TF_i) / (n·m) + 1 / (2n)
- APFDc = Σ_i (Σ_{j=TF_i..n} t_j − ½ t_{TF_i}) / (m · Σ_j t_j)
- TTFF = seconds until the first failing test finishes
- Budget recall at x% = share of failing tests that finish within x% of the suite's total time

A failure = a failing test class in that job.

Cost (E7, `core/eval/budget.py`):

- Fail-fast saving = Σ over failing jobs of (suite duration − TTFF), assuming CI stops at the first failure
- Money = runner-minutes saved × price per runner-minute; CO₂ = runner-minutes saved × energy per runner-minute × grid carbon intensity. Every rate lives in `configs/cost.yaml` with its source and a low–high range
- Net saving = saving − ranker overhead (features + scoring + retraining amortised per job)

Selection (stretch E7a/E7b only):

- Time saved = 1 − (duration of tests run) / (suite duration), per job, averaged over jobs
- Job detection rate = share of failing jobs in which at least one failing test was run
- Failure miss rate = share of failing tests that were skipped

## Stretch spec: E7a and E7b

Build only if ahead of schedule after Gate 4. Otherwise these become product v0.3 and part of Ch 6.

**E7a, safe test selection.**

- Run tests in fused-score order. Stop when the summed P of the tests not yet run falls below τ_t. Skipped tests are deferred to a periodic full run; in the simulation their verdicts are known, so misses can be counted.
- err_t = 1 if job t has a failing test and none of its failing tests were run, else 0.
- Adaptive conformal inference (ACI, Gibbs & Candès 2021) after each job: τ_{t+1} = max(0, τ_t + η (α − err_t)), with target miss rate α (e.g. 5%) and step size η. τ starts from the value tuned on validation. A miss lowers τ, so more tests run on the next job.
- Compare: run everything; the fixed budgets from E4; a fixed τ tuned on validation; ACI. Report time saved against the observed miss rate and the target.
- ACI bounds the long-run miss rate even under drift, but only on average over many jobs; short windows can exceed the target.

**E7b, exploration for skipped tests.**

- Under selection, skipped tests produce no verdicts, so a deployed model learns only from the tests it ran. Simulate this "observed labels only" mode and compare P-model quality and E7a's miss rate against training on full labels.
- Fix: each skipped test still runs with probability ε (e.g. 0.05), or tests with few recent runs get a bonus (UCB-style). Measure how much of the gap this closes and what it costs in time.

## Experiments

| # | Question | Output | Status |
| --- | --- | --- | --- |
| E1 | Does ML beat simple orderings? | baselines × APFD/APFDc/TTFF | MVP |
| E2 | What does each signal add? | P → P+R → P+C → P+R+C, p-values, A12; R components | MVP |
| E3 | Does the formula match a learned ranker? | table + SHAP plot | Cut 8 Dec |
| E4 | How much is caught on a tight budget? | recall at 10/25/50% per method | MVP |
| E5 | Does it hold for new tests? | APFD on jobs with history-less tests | Cut 8 Dec |
| E6 | Does it generalise across projects? | per-project table | MVP |
| E7 | What does better ordering save? | fail-fast minutes, money, CO₂, net of overhead | Cost report |
| E7a | How much CI time can be skipped safely? | time saved vs miss rate, fixed τ vs ACI | Stretch |
| E7b | Does skipping starve the model, and does exploration fix it? | model quality and miss rate, full vs observed labels | Stretch |

## Cut list (in order, when a gate slips by more than 2 days)

1. Overhead timing in E7 (keep fail-fast savings and the money/CO₂ conversion)
2. The money/CO₂ conversion (keep fail-fast savings, which come straight from TTFF)
3. `tcp rank` explanations reduced to a minimal one-line format
4. BM25 inside R (keep co-change and co-failure)

Never cut: the temporal split, the baselines, E2, E4.
