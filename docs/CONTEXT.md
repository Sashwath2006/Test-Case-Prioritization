# Project context

Background for anyone picking this project up, Sashwath or an AI agent. Read it with [`AGENTS.md`](../AGENTS.md) (rules for working on the code), [`PLAN.md`](PLAN.md) (scope and schedule) and [`ARCHITECTURE.md`](ARCHITECTURE.md) (code layout and design decisions). [`PRODUCT.md`](PRODUCT.md) covers what happens after the thesis.

Last updated: Tue 8 Dec 2026.

## The project in plain words

CI runs a project's whole test suite on every commit. Big suites take minutes or hours, and if the failing test sits near the end, the developer waits that long to learn that something broke.

This project reorders the tests so the ones most likely to catch this commit's bug run first (test case prioritization, TCP), and measures what that saves in CI time, money and energy. After the thesis, the same code becomes an open-source tool that works on any git repository (see PRODUCT.md).

Each test class in a CI job gets three separate signals:

- **P, failure probability.** Tests that failed often or recently tend to fail again. An XGBoost classifier learns this from the test history.
- **R, change relevance.** How related a test is to the files this commit changed, using only things every repository has: how often the test and those files were edited together in past commits (co-change), how similar the diff text is to the test's text (BM25), and how often the test failed when those files changed before (co-failure). Name and package matching is an optional extra.
- **C, execution cost.** How long the test takes. A cheap test that catches the same failure gives the answer sooner.

A formula fuses them: `score = α log P + β log(ε + R) − γ log C`. High risk, high relevance and low cost run first.

The contribution is the ablation (E2): adding one signal at a time (P, P+R, P+C, P+R+C) and showing what each adds. That is why P, R and C stay in separate modules.

Analogy for the viva: a mechanic checks the parts near the repair you just had (R) and the parts that broke before (P), and does the quick checks before the slow ones (C).

One line: *Run the tests most likely to catch this commit's bug, cheapest first, in any language, and prove that each signal helps.*

## Dataset

RTPTorrent (MSR 2020), version 1.0: Zenodo record 3712290, DOI 10.5281/zenodo.3712290. It holds real CI histories (2007–2016) of 20 open-source Java projects: for each job, the test classes that ran, their verdicts and durations, and the commit. Each project's Git repository supplies the diffs and source text. The facts that shape the design (a test is a test class, the job is the unit, no timestamps so jobs are ordered by `seq`) are in `AGENTS.md` under "RTPTorrent facts".

Projects (chosen 8 Dec from the real files; counts are jobs that have a commit):

- **okhttp** (github.com/square/okhttp): HTTP client library. 5,497 jobs (of 9,772; the rest have no commit mapping), 779 failing, median 47 test classes per job, about 1.9 jobs per build. Main results project.
- **cloudify** (github.com/CloudifySource/cloudify, archived): cloud deployment platform. 4,973 jobs, 496 failing, median 48 test classes, the most CI time of the usable projects. Results project and the cost story.
- **titan** (github.com/thinkaurelius/titan): graph database. 941 jobs, 254 failing, very slow tests (about 68 s per class), about 2.5 jobs per build. Third results project.
- **HikariCP** (github.com/brettwooldridge/HikariCP): JDBC connection pool. 1,577 jobs, 125 failing, but only 14 distinct test classes per job (it logs most classes twice per job), so it fails Gate 1. Small and fast: the development project.

These come from a first pass over the files on 8 Dec; `results/phase1_join_report.md` has the final Gate 1 numbers. The TCPFramework study (Chojnacki & Madeyski 2026) found sling's repository unavailable and jcabi-github missing many commits or files, so neither is a backup, and DSpace has too few failing jobs.

## Glossary

- **Job:** one CI run of the suite for one commit; the unit that is ranked and evaluated. One build can have several jobs.
- **Build:** the jobs Travis ran together for one push (for example several JDK versions); they run at the same time and build the same commits.
- **seq / build_seq:** the order of jobs (rank of `job_id`) and of builds. A feature for a job may use only jobs from builds with a smaller `build_seq`, never its sibling jobs.
- **Temporal split:** builds in time order, cut so that the first part holds 60% of the eligible failing jobs (training), the next 10% (validation, where all tuning happens) and the last 30% (testing). Cuts fall only between builds. Never shuffled.
- **Offender:** a job that broke a run of green builds, i.e. a new regression rather than a test that keeps failing.
- **APFD:** how early the failures are found, by position in the order (1 is best).
- **APFDc:** the same, weighted by test durations, so it measures how early in time.
- **TTFF:** time to first failure, in seconds.
- **Budget recall at x%:** share of failing tests that finish within x% of the suite's total time.
- **Co-change:** a test file and a source file edited in the same commits; mined from `git log`.
- **BM25:** a standard text-search ranking; here the diff is the query and the test files are the documents.
- **Gate:** a result that must exist before the next phase starts (see PLAN.md).
- **Fail-fast saving:** CI time saved on failing jobs when CI stops at the first failure and failures come earlier.
- **Safe selection, ACI, exploration (stretch):** skipping low-risk tests with a threshold that adaptive conformal inference keeps at a target miss rate, while still running a few skipped tests so the model keeps learning. Spec in PLAN.md.

## Where things are

- The original implementation plan of 18 Oct 2026 is a separate document, not in this repository. `docs/PLAN.md` replaced its schedule and scope on 8 Dec; its component specs and rationale still hold.
- This repository:
  - `AGENTS.md` (rules), `README.md` (GitHub front page), `docs/PLAN.md`, `docs/CONTEXT.md` (this file), `docs/ARCHITECTURE.md`, `docs/PRODUCT.md`.
  - `src/tcp/core/` (language-neutral core), `src/tcp/ingest/` (input adapters), `src/tcp/integrations/` (CLI and runner adapters). `tests/test_layers.py` keeps the core free of the other layers.
  - `data/raw/rtp-torrent-v1.zip`: the dataset archive (4.14 GB, MD5 checked). `data/raw/rtptorrent/`: the parts we use, unpacked by `scripts/extract_rtptorrent.py`. `data/` is git-ignored.
  - `scripts/build_data.py` writes `data/processed/<project>/{jobs,test_runs}.parquet`; `scripts/join_report.py` writes `results/phase1_join_report.md`.
  - `notes/`: private working notes (schedule, open personal questions). Git-ignored, never pushed.
  - `scripts/fetch_rtptorrent.sh`: resumable download with MD5 and zip checks.

## Status on 8 Dec 2026

Phase 1 is done: Gate 1 passed on 8 Dec for okhttp, cloudify and titan (`results/phase1_join_report.md`). Phase 2 is done too, a week early: harness, baselines, history features with the leakage test, the XGBoost failure model and E1. Gate 2 passed on 8 Dec (`results/e1_baselines.md`). Phase 3 (R, C, fusion, E2) is next. The schedule was rebuilt on 8 Dec (PLAN.md).

Done:

- Repo scaffold, pinned dependencies, Makefile (with `help`, `lint`, `format` and `clean` targets since 8 Dec).
- `core/schema.py` (moved from `ingest/schema.py` on 8 Dec): the common `jobs` and `test_runs` tables, with validation.
- `scripts/survey.py`: ranks RTPTorrent projects against the Gate 1 criteria. Checked only on a fake dataset so far.
- `ingest/rtptorrent.py::build_tables`: joins the two RTPTorrent CSVs into `jobs` and `test_runs`, with `seq` and the verdict and duration rules.
- `ingest/git_diffs.py::numstat`: per-commit `git diff --numstat -M` against the first parent, handling renames, binary files and root commits, cached to Parquet.
- Dataset version fixed to v1.0 and recorded in `configs/projects.yaml`.
- 8 Dec: dataset downloaded (MD5 and zip checked) and the needed parts unpacked (`scripts/extract_rtptorrent.py`). Adapter and schema reworked for the real archive (inferred builds with `build_id` / `build_seq`, `commit_shas` with the union of changed files, head commit from Git, `is_offender` / `is_pr`), `git_diffs.check_repo`, and the Phase 1 scripts `build_data.py` and `join_report.py`, tested end to end on a tiny project.
- 8 Dec: `core/eval/metrics.py` (APFD, APFDc, TTFF, budget recall) with two hand-worked examples in `tests/test_metrics.py`; built ahead of Phase 2 because it needs no data.
- 8 Dec: package split into `core` / `ingest` / `integrations` (placeholders moved: `features/` became `core/signals/`; `models/`, `fusion/`, `eval/`, `explain/` moved under `core/`; `cli.py` moved to `integrations/cli.py` and the `tcp` entry point in `pyproject.toml` now points there). `tests/test_layers.py` added. Docs written: README, ARCHITECTURE, PRODUCT; PLAN and CONTEXT updated.
- 8 Dec: `core/eval/harness.py` (temporal replay over builds, splits, `summarize`), `core/eval/baselines.py` (original, random, shortest-first, recently-failed, fixed published orders), `metrics.optimal_order`, `ingest/rtptorrent.read_published_orders`, and `experiments/e1_baselines.py` with `configs/experiments/e1.yaml`. On the test window, recently-failed is by far the strongest baseline (APFD 92.8% okhttp, 92.5% cloudify, 78.3% titan; optimal 97–99%).
- 8 Dec: `core/signals/history.py` (`TestHistory`, `history_features`: 15 features, one implementation for training tables and live ranking) with `tests/test_history.py` and `tests/test_no_leakage.py`. About 2–3 s for all of okhttp's 236k runs. On their own, the smoothed-failure and time-since-failure features separate failing runs well (ROC AUC 0.93–0.96 on okhttp and cloudify, 0.86 on titan, all runs pooled).
- 8 Dec: `core/models/failure_model.py` (XGBoost on the 15 history features, refit every 50 jobs on all history so far, `scale_pos_weight`; recently-failed score until the first fit) and `core/eval/stats.py` (Wilcoxon, A12). Gate 2 passed: P-only APFD 93.9 / 94.5 / 77.6% against random's 50.0 / 49.1 / 52.0%. Finding: P-only only matches recently-failed (means between 0.7 below and 2 above it on the test window, more jobs lost than won on every project; on titan's validation window 73.4 vs 80.5). One run of the model varies by about ±0.7 APFD points with the seed and by up to 0.9 between the Mac and Linux (1.7 on HikariCP). Recently-failed is a hard baseline, as LRTS (Cheng et al. 2024) also found.

Not done:

- The rest of Phases 2–4. Those modules exist only as placeholder files.
- No report chapters in `report/`. Check whether any were written elsewhere.

8 Dec cleanup: ruff added (dev dependency and `[tool.ruff]` in `pyproject.toml`, line length 110) and the whole codebase formatted and lint-clean; stale week tags in placeholder docstrings replaced with the module's job and its phase; `build_tables` now keeps `parent_sha` as `None` under pandas 3 too; `TEST_CSV_COLUMNS` shared by the adapter and its test; empty `plugins/` and `demo/` removed (the pytest plugin will live in `integrations/runners/`); `.gitignore` extended; Apache-2.0 `LICENSE` added and declared in `pyproject.toml`.

Tests: 97 tests, all passing on 8 Dec in copies with Python 3.13 / pandas 3.0.5 and with Python 3.11 and the pinned versions, and the 83 before the failure model also on the Mac. Before the model was added, E1 matched byte for byte between the copies and the Mac. With the model it does not: same package versions, but P-only differs by up to 0.9 APFD points on the results projects (1.7 on HikariCP) between the Mac (arm64) and Linux (x86), about as much as changing the XGBoost seed. The Mac's run is the one committed. On macOS XGBoost needs `brew install libomp`. `make lint` is clean.

Git: public repository github.com/Sashwath2006/Test-Case-Prioritization. A history audit on 8 Dec found no secrets and no large or generated files in any commit (whole history about 350 KiB). On 8 Dec the history was rewritten so every commit uses one author identity (the GitHub noreply address).

## Decisions log

- **18 Oct 2026.** Original plan: 3 projects, 4 baselines, P + R + C with formula fusion, experiments E1–E6.
- **29 Oct 2026.** Use RTPTorrent v1.0, the version the paper cites, so its APFD figures are a valid sanity check. v0.9 is the fallback.
- **8 Dec 2026, re-plan (PLAN.md).** Cut: GitHub Action, E5 cold-start study, E3 learned ranker + SHAP, the pytest plugin demo with its JUnit adapter (both move to product v0.1), and the third project.
- **8 Dec 2026, projects.** okhttp and cloudify for results, HikariCP for development, titan as backup (replacing DSpace, sling and jcabi-github). Later the same day: a third results project. A first pass suggested HikariCP, but it counted duplicate rows; the join report shows HikariCP fails the median-test-classes bar (14), so titan, which passes every check, is the third results project.
- **8 Dec 2026, data (after inspecting the v1.0 archive).** (1) A job's changed files are the union over all the commits it built. (2) Changed files come from `-patches.csv`; Git supplies line counts, head commits and (later) file text. (3) Time is counted in builds: features may use only earlier builds, splits are by `build_seq`; builds are inferred from consecutive job ids with identical commits and checked against Travis build ids. (4) The dataset's `baseline/` orders are used to check metrics and harness, as two extra baselines (matrix-naive, matrix-conditional-prob) and as the optimal ceiling. (5) E1 and E2 are reported on all failing jobs and on the offenders subset. (6) Three results projects: okhttp, cloudify, titan.
- **8 Dec 2026, scope ("option C").** R is language-neutral (co-change and BM25, plus co-failure; name rules optional). The cost work shrinks to a cost report (E7: fail-fast savings, money and CO₂, net of overhead). Safe selection with ACI (E7a) and exploration (E7b), agreed earlier the same day, move to stretch and to product v0.3.
- **8 Dec 2026, architecture (ARCHITECTURE.md).** Unit of a test = test file (class in Java); Parquet store for the thesis, SQLite for the product; XGBoost for the thesis, scikit-learn HistGradientBoosting as the product default; test identity = repo-relative test file path; default product mode `order`; rename `tcp` before v0.1; layers `core` / `ingest` / `integrations`.
- **8 Dec 2026, product (PRODUCT.md).** After the thesis, release as an open-source CLI and Python library delivered through a GitHub Action and test-runner plugins (pytest first; Jest and JUnit 5 next; an MCP/agent tool), not as SaaS. v0.1 planned for January–February 2027.
- **8 Dec 2026, evaluation harness.** Rankers see only pre-run columns (no verdicts, durations of the current run or offender flag) and observe a build only after all its jobs are scored, so the leakage rule holds by construction. The ceiling is computed, not read from `baseline/`. The paper's Table 3 figures do not reproduce on v1.0, so the 29 Oct reason for v1.0 no longer holds as stated; the harness is checked against the published v1.0 orders instead (AGENTS.md). Split rule (Sashwath): the 60/10/30 cuts are counted in eligible failing jobs, because failures cluster early and counting builds left 31 test jobs on cloudify.
- **8 Dec 2026, Gate 2.** Passed. P-only is level with recently-failed rather than better; logged as a finding, not tuned away on the test window. Any model changes (training window, class weighting) are tried on the validation window only.
- **8 Dec 2026, repository.** Apache-2.0 licence. Personal notes live in the git-ignored `notes/` folder; public docs keep no schedule or personal details.

## Ideas considered on 8 Dec (not in scope)

Material for Ch 6 "Future work", or to pick up only if time is left after Gate 4. Effort estimates are rough. The product roadmap is in PRODUCT.md.

- **Self-tuning fusion with a contextual bandit.** Thompson sampling over a grid of α, β, γ, with each job's APFDc as the reward; compare with RETECS (Spieker et al. 2017). About 5–6 hours.
- **Code embeddings for R.** Embed the changed code and each test class with a small local model (for example through Ollama). Mattis et al. (2024) found embedding models best at judging test relevance and simple IR surprisingly competitive, so BM25 comes first. About 1–1.5 days.
- **Drift-triggered retraining.** Retrain only when a drift detector such as ADWIN fires, instead of every 50 jobs. About 3 hours.
- **Cross-project transfer.** Train on one project and rank another with no history. About 2 hours if the pipeline is generic.
- **What-if CI replay dashboard.** Replay history under each strategy and show runner-minutes, money, CO₂ and failures caught over time. About 4 hours.
- **Skip tests for docs- or config-only diffs.** Measure how many jobs qualify and whether any still failed. About 2 hours.
- **Future work only:** flaky test detection and quarantine, build outcome prediction with a smoke suite, duration-balanced test sharding, suite minimization from co-failure clusters, a GNN on the file–test graph, LLM-written pull-request comments, mutation testing.

Related work gathered on 8 Dec: Peng, Shi & Zhang, ISSTA 2020 (IR-based TCP on real failures, hybrids with history and cost); Mattis, Dürsch & Hirschfeld 2019 (lexical test prioritization); CEMENT (test–code links from co-evolution, arXiv 2203.11343); Machalica et al. 2019 (Facebook predictive test selection); Microsoft "Data-driven test selection at scale"; DANTE (ICSE 2026, training-free selection and prioritization); Chojnacki & Madeyski 2026 (TCPFramework on RTPTorrent, code at github.com/LechMadeyski/MSc25TomaszChojnacki).

## Open questions

1. The product's new name (decide before v0.1, after checking PyPI, npm and GitHub).

## Starting a session

1. Read `AGENTS.md`, this file and `docs/PLAN.md` (and `docs/ARCHITECTURE.md` before adding a module), plus `notes/PRIVATE.md` if it exists.
2. Run `make lint test` and `git log --oneline -15`, and check which gate outputs exist in `results/`.
3. If the dataset archive is incomplete, resume the download first.
4. Work on the next unchecked task in the current phase.
5. At the end, update the Status and Decisions sections of this file.
