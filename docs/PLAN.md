# Plan

Revised Tue 8 Dec 2026, and updated again the same day after the architecture decisions (package split, project picks, language-neutral relevance, smaller cost layer). This version replaces the schedule and scope of the 18 Oct plan (the "Cost-Aware TCP: Implementation Plan" document, kept outside this repository); earlier versions of this file are in git history. The docx's component specs and rationale still hold where this file does not override them.

Why the re-plan: work paused on Thu 29 Oct in Phase 1, and the old plan's feature freeze (Sun 6 Dec) has passed. Background, status and open questions are in [`CONTEXT.md`](CONTEXT.md); code layout and design decisions in [`ARCHITECTURE.md`](ARCHITECTURE.md); the post-thesis product in [`PRODUCT.md`](PRODUCT.md).

**Assumptions:** submission on Sun 27 Dec 2026, and about 5 hours of work a day until then. With much less time, even the MVP does not fit: drop the cost report first.

## Scope

**MVP (must ship):** the pipeline on 3 RTPTorrent projects (okhttp, cloudify and titan; HikariCP for development); 4 baselines (original order, random, shortest-first, recently-failed), plus the dataset's published matrix-naive and matrix-conditional-prob orders and the optimal order as a ceiling; P + R + C with formula fusion, where R is language-neutral (co-change and BM25, plus co-failure); APFD, APFDc, TTFF and budget recall; experiments E1, E2, E4 and E6; per-test explanations in `tcp rank --build <id>`, which is the demo.

**Cost report (after Gate 3 only):** E7: fail-fast savings; cost in runner-minutes, money and CO₂; net saving after the ranker's own overhead.

**Stretch (only if ahead after Gate 4; otherwise product v0.3 and report Ch 6):** E7a safe test selection with an adaptive conformal threshold; E7b exploration for skipped tests. Spec below.

**Cut on 8 Dec:** GitHub Action; E5 cold-start study (the cold-start fallback inside R stays); E3 learned ranker + SHAP; `ingest/junit_xml.py` and the pytest plugin demo (both move to product v0.1). The third project was cut too, then restored the same day: titan passes Gate 1 (HikariCP does not: median 14 test classes per job).

**Future work only (report Ch 6):** see "Ideas considered" in CONTEXT.md and the roadmap in PRODUCT.md.

## Phases and gates

Tick tasks (`[x]`) as they are committed. Paths are relative to `src/tcp/`.

### Phase 1: Data feasibility (finish Tue 8 – Thu 10 Dec)

- [x] Repo scaffold, `core/schema.py`, `tests/test_schema.py`, `scripts/survey.py`
- [x] `ingest/git_diffs.py::numstat`: commit exists, first parent, `git diff --numstat -M`, cache to `data/interim/<project>_diffs.parquet`
- [x] Package split into `core` / `ingest` / `integrations`; `tests/test_layers.py` guards the dependency rule (8 Dec)
- [x] Download v1.0 (MD5 and zip checked) and unpack the parts we use with `scripts/extract_rtptorrent.py` (8 Dec)
- [x] Adapter and schema for the real archive: `build_id` / `build_seq` (inferred builds), `commit_shas` with the union of changed files from `-patches.csv`, head commit from Git, `is_offender` / `is_pr`; `git_diffs.check_repo` (8 Dec)
- [x] `scripts/build_data.py` → `data/processed/<project>/{jobs,test_runs}.parquet`; `scripts/join_report.py` → `results/phase1_join_report.md` (Gate 1 table, build-inference check, commit-date order on 50 sampled jobs); tested end to end on a tiny project (8 Dec)
- [x] Run `scripts/build_data.py` and `scripts/join_report.py` on the real data; commit `results/phase1_join_report.md` (8 Dec)
- [x] `make survey` → `results/phase1_survey.csv` (all projects except SonarQube) (8 Dec)
- [x] Confirm the projects from the join report: okhttp, cloudify, titan (HikariCP for development) (8 Dec)

**Gate 1 passed on Tue 8 Dec** for okhttp, cloudify and titan (`results/phase1_join_report.md`); HikariCP fails only the test-class bar and stays the development project.

**Gate 1** (per project, on jobs that have a commit): commits found in repo ≥ 95% · jobs with changed files ≥ 70% · failing jobs ≥ 100 · median test classes per job ≥ 20 · durations above the 0.01 s floor ≥ 80% · duration spread p90/p10 > 5× · `seq` unique and ≥ 90% of sampled jobs in commit-date order · no Travis build split by the build inference. Also reported: build agreement and merged builds.
Fallbacks: missing commits → `git fetch --all` + `refs/pull/*`, else swap project · few diffs → `--unshallow`, root commits vs empty tree · few failures → swap in titan · slow ingest → one `git log --numstat --format=%H` pass per repo.
Known from the TCPFramework study (Chojnacki & Madeyski 2026): sling's repository is unavailable and jcabi-github has many missing commits or files, so neither is a backup; DSpace has too few failing jobs.

### Phase 2: Harness, baselines, failure model (Fri 11 – Tue 15 Dec)

- [x] `core/eval/metrics.py`: APFD, APFDc, TTFF, recall at 10/25/50% of suite time; unit tests on 2 hand-worked examples (8 Dec)
- [x] `core/eval/harness.py`: 60/10/30 split in `build_seq` order (whole builds); run any ranker over the test jobs (only jobs with `has_failure`, and at least 6 test cases, as in the TCPFramework study); report on all failing jobs and on the offenders subset (8 Dec). A ranker sees only pre-run columns and learns from a build only after all its jobs are scored.
- [x] Baselines in `core/eval/baselines.py`: original order (`orig_index`), random (mean of 10 seeds), shortest-first, recently-failed (α = 0.8); the dataset's published orders (matrix-naive, matrix-conditional-prob) through `FixedOrder`; the optimal ceiling from `replay_optimal` (8 Dec)
- [x] Harness check (8 Dec, `results/e1_baselines.md`): CI order and optimal order match the published `untreated` and `optimal-failure` orders on every failing job; our recently-failed ranker lands within 2 points of the published orders. The paper's Table 3 figures do not reproduce on v1.0 (okhttp 91.7% vs 79.5%), so they are no longer a target (AGENTS.md).
- [x] Split rule (Sashwath, 8 Dec): the 60/10/30 cuts are counted in eligible failing jobs, not builds, because failures cluster early. Test windows: 215 / 149 / 76 jobs (okhttp / cloudify / titan), validation 72 / 49 / 24; counting builds gave only 69 / 31 / 36 and 80 / 18 / 14. Whole builds and time order as before.
- [x] `core/signals/history.py` + `tests/test_no_leakage.py` (8 Dec): 15 per-test history features from earlier builds only (counts, rate, recency, streak, last 5/10 runs, flips, fast and slow smoothed failure). The leakage test flips or removes every later build and checks the features do not move; the fast smoothed feature equals the recently-failed baseline's score
- [x] `core/models/failure_model.py`: XGBoost P(fail), expanding-window retrain every 50 jobs, `scale_pos_weight` (8 Dec). Before the first fit (10 failing runs) it ranks by the recently-failed score. `core/eval/stats.py` (Wilcoxon signed-rank, A12) came forward from Phase 3 for the Gate 2 check
- [x] E1 → `results/e1_baselines.csv` and `.md` (8 Dec, `experiments/e1_baselines.py`, about 4 minutes)

**Gate 2:** P-only XGBoost beats random on APFD on all 3 projects. **Passed 8 Dec** (the Mac's run): APFD 93.9 / 94.5 / 77.6% against random's 50.0 / 49.1 / 52.0% (Wilcoxon p ≤ 5e-10, A12 0.83–0.98). Against recently-failed P-only is level, not better: mean APFD 93.9 vs 92.8, 94.5 vs 92.5, 77.6 vs 78.3, but it loses more jobs than it wins on all three (27 / 49, 12 / 24, 23 / 37; no p below 0.05) and trails on titan's validation window (73.4 vs 80.5). Whether R and C lift it above recently-failed is the question E2 answers.

Run-to-run variation: P-only's mean APFD moves by about ±0.7 points with the XGBoost seed (SD 0.57 on titan, 0.71 on HikariCP over 5 seeds), and the same code on the Mac and on Linux differs by up to 0.9 points on the results projects (1.7 on HikariCP), within the seed range. Differences that small between model-based rankers are noise unless averaged over seeds.

### Phase 3: Core method (finished Thu 10 Dec)

- [x] `core/signals/change.py`, language-neutral R (10 Dec):
  - co-change: how often each test file and the changed files were edited in the same past commits (incremental inverted index from builds `< b`, zero-prior shrinkage `k=2.0`)
  - BM25 between the diff text and each test class's source at that commit (point-in-time `git cat-file --batch` blob cache in `ingest/change_context.py`, zero-overlap guard)
  - co-failure relevance (zero-prior shrinkage `k=2.0`, smoothed over builds `< b`)
  - path similarity (`path_sim`, day-0 token Jaccard); optional extra: name match from `configs/naming/java.yaml` (`use_naming_rules=False` by default)
- [x] Cold-start fallback: no history → co-change, BM25 and path relevance + neutral/recency P prior (10 Dec)
- [x] `core/signals/cost.py`: Welford online mean duration and variance, median of last 5 runs, job-median cold-start fallback, corrupt-duration clamping (10 Dec)
- [x] `core/fusion/engine.py`: score = α log P + β log(ε + R) − γ log C; NaN-before-clipping guards, `FusionBreakdown`, validation-only grid tuning (10 Dec)
- [x] E2 ablation (P, P+R, P+C, P+R+C) with Wilcoxon signed-rank + Vargha-Delaney A12 → `results/e2_ablation.{csv,md}`, `e2_ablation_stats.csv`, `e2_tuned_weights.csv`; R components and language-neutral R vs name rules reported (10 Dec)

**Gate 3 passed on Thu 10 Dec:** E2 complete on all 3 main projects (`okhttp`, `cloudify`, `titan`). Sashwath gave **GO** for the E7 cost report.

### Phase 4: Results, demo, cost report (finished Thu 10 Dec)

- [x] E4 budget curves → `results/e4_budget.{csv,md}` + `report/figures/e4_budget.png` (15 time-budget points 5%–100%, 10 Dec)
- [x] E6 per-project table → `results/e6_projects.{csv,md}` + `results/e6_macro_summary.csv` (10 Dec)
- [x] `core/explain/explain.py` + `tcp rank --build <id>` (in `integrations/cli.py`): per-test one-line driver reasons, `--job`, `--top`, `--json`, verified on `HikariCP` (10 Dec)
- [x] Cost report (E7) (10 Dec):
  - [x] `core/eval/budget.py`: fail-fast savings; money and CO₂ from `configs/cost.yaml` (low/mid/high rates with public sources)
  - [x] Overhead timing: logged `mean_latency_ms` per job + measured XGBoost retrain time per fit across all test-split jobs; net saving and break-even fail rate
  - [x] E7 → `results/e7_cost.{csv,md}`

**Gate 4 (Thu 10 Dec): feature freeze passed.** All Phase 3–4 code, tests (141 passing), and experiment results are frozen; only report figures and write-up remain.

### Phase 5: Write-up (Tue 22 – Sun 27 Dec)

Writing starts before this phase: draft Ch 1 (introduction) and Ch 2 (literature review) in the evenings from 8 Dec, and Ch 3 (design, from ARCHITECTURE.md) during Phase 3.

- [x] Report figures built from `results/*.csv` into `report/figures/` (10 Dec: E2, E4, E7)
- [x] Ch 1 introduction, Ch 2 literature review, Ch 3 problem formulation and experimental design, with the reference list in `report/references.md` (11 Dec)
- [x] Ch 4 implementation, Ch 5 evaluation, Ch 6 discussion, threats to validity and future work (including the product roadmap) (11 Dec, drafts)
- [x] Abstract rewritten with the real numbers; SDG 9, plus SDG 12/13 backed by the CO₂ result (11 Dec)
- [x] Viva slides, about 12: problem, gap, design, E2, E4, E7, demo, limits (20 Dec: `report/viva_slides.pptx`, 13 slides + 3 backup, built by `report/slides/build_deck.py`)
- [x] README with `make reproduce`; pinned dependencies; results CSVs committed (10 Dec)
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
| E1 | Does ML beat simple orderings? | baselines (ours and the dataset's matrix orders, optimal as ceiling) × APFD/APFDc/TTFF, all failing jobs and offenders | MVP |
| E2 | What does each signal add? | P → P+R → P+C → P+R+C, p-values, A12; R components; all failing jobs and offenders | MVP |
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
