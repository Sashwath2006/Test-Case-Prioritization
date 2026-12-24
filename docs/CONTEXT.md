# Project context

Background for anyone picking this project up, Sashwath or an AI agent. Read it with [`AGENTS.md`](../AGENTS.md) (rules for working on the code), [`PLAN.md`](PLAN.md) (scope and schedule) and [`ARCHITECTURE.md`](ARCHITECTURE.md) (code layout and design decisions). [`PRODUCT.md`](PRODUCT.md) covers what happens after the thesis.

Last updated: Thu 24 Dec 2026.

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

## Status on 24 Dec 2026

Phases 1–4 are complete (Gates 1–4 passed):

- **Phase 1 (Gate 1 passed 8 Dec):** `okhttp`, `cloudify`, and `titan` pass (`results/phase1_join_report.md`); `HikariCP` kept as the fast development project.
- **Phase 2 (Gate 2 passed 8 Dec):** harness, baselines, `TestHistory`, `FailureModel`, and E1 (`results/e1_baselines.{md,csv}`).
- **Phase 3 (Gate 3 passed 10 Dec):**
  - `core/signals/cost.py`: `TestCost` (`COST_FEATURES`, Welford mean/variance, last-5 median, job-median cold-start fallback, corrupt-duration handling) + `tests/test_cost.py`.
  - `core/signals/change.py` + `ingest/change_context.py`: language-neutral `TestChange` (`co_change`, `bm25_sim`, `co_failure`, `path_sim`; optional `name_match` off by default), zero-prior shrinkage (`k=2.0`), point-in-time `git cat-file --batch` blob-SHA cache with missing-commit fallback + `tests/test_change.py`.
  - `core/fusion/engine.py`: `FusionRanker`, `fuse_scores` (NaN-before-clipping guards), `FusionBreakdown`, validation-only tuning (`collect_validation_signals`, `tune_fusion_weights`) + `tests/test_fusion.py`.
  - `tests/test_no_leakage.py` extended over `history`, `cost`, and `change` features.
  - E2 ablation (`experiments/e2_ablation.py` → `results/e2_ablation.{md,csv}`, `e2_ablation_stats.csv`, `e2_tuned_weights.csv`): on `cloudify`, `p_r` lifts APFD to `97.44%` (+2.97 pp over `p_only`, $p=3.17\times 10^{-5}$) and APFDc to `93.06%`; on `okhttp`, `p_r` lifts APFD to `94.93%` while `p_r_c` lifts APFDc to `88.67%` (vs. `87.97%` `p_only`, `87.59%` `recently_failed`); language-neutral `R` matches Java naming rules (`<= 0.04 pp` difference). Gate 3 passed; Sashwath approved GO for E7.
- **Phase 4 (Gate 4 feature freeze passed 10 Dec):**
  - E4 (`experiments/e4_budget.py` → `results/e4_budget.{csv,md}`, `report/figures/e4_budget.png`): 15-point budget recall curves (`5%..100%`) with `0.0050 pp` parity against E2.
  - E6 (`experiments/e6_projects.py` → `results/e6_projects.{csv,md}`, `e6_macro_summary.csv`): `p_r` leads macro APFD (`90.04%`, avg rank `2.33`); `p_r_c` leads non-oracle macro APFDc (`84.22%`, avg rank `3.00`) and TTFF (`170.1 s` vs. `243.3 s` `recently_failed`, `826.6 s` `original`).
  - Explainability & CLI (`core/explain/explain.py`, `integrations/cli.py`): `tcp rank --build <id>` with one-line driver explanations, `--job`, `--top`, and `--json`, verified on `HikariCP` build `72150503` + `tests/test_explain.py` and `tests/test_cli.py`.
  - E7 (`configs/cost.yaml`, `core/eval/budget.py`, `experiments/e7_cost.py` → `results/e7_cost.{csv,md}`): across the 3 main projects' test splits (440 failing / 6,006 total jobs), `p_r_c` saves **2,687.8 runner-minutes net** over `original` (`$21.50–$86.01`, `0.1344–1.9352 kg CO2e`) with just `1.68 min` total ML overhead and break-even fail rates `0.0002%–0.046%` (vs. observed `5.9%–18.45%`).
- **Phase 5 (report and viva hardening, 11 Dec):** code frozen at the Gate 4 commit `dee67d6` (`git diff --quiet dee67d6 -- src experiments` holds). A read-only audit cross-checked the report drafts against `results/*.csv`; `report/00` and `04`–`07` were then corrected:
  - Holm–Bonferroni over the 54 headline E2 comparisons: 5 survive (`cloudify` APFD gains for `p_r` and `p_r_c`; three `okhttp` APFD losses when cost is added). After correction no arm beats `recently_failed` on any main project.
  - `p_r_c` is on par with `recently_failed` on macro APFDc (`84.22%` vs. `84.18%`); the macro TTFF lead comes mostly from `titan` and is not significant there (`p = 0.73`).
  - E7 attribution: `p_only` alone nets `99.3%` of `p_r_c`'s `2,687.8` net minutes, `recently_failed` nets `2,405.1`, and `titan` contributes `87%`.
  - Java naming rules fire on only `0.34–1.81%` of test-split runs (`0/164` failing runs on `titan`), so naming parity (`≤ 0.23 pp`) is no longer presented as cross-language evidence.
  - P is described as an uncalibrated risk score and the `FailureModel` window as expanding; seven threats to validity added (fail-fast assumption, split placement, overhead scope, multiple comparisons, `titan` dominance, tie-breaking without a zero weight, uncalibrated P).
  - `scripts/report_tables.py` → `results/e2_holm_and_naming.csv` backs the report-only numbers (`tests/test_report_tables.py`).
  - Chapters 1–3 drafted (`report/01_introduction.md`, `02_literature_review.md`, `03_problem_formulation.md`) with 33 IEEE references in `report/references.md`, each checked against Crossref (DataCite for the Zenodo dataset).
- **Post-freeze product commits (17 Dec):** ten commits from a separate session added OSS adapters (`ingest/junit_xml.py`, `pytest_json.py`, `generic_csv.py`), `integrations/oss_state.py` (`.tcp/` Parquet history), CLI subcommands (`init`, `observe`, `oss-rank`), a pytest plugin with a `pytest11` entry point, `.github/actions/tcp-action/`, `docs/dashboard.html`, `docs/showcase.html`, `CONTRIBUTING.md`, `docs/getting-started.md` and a rewritten README. `tcp.core`, `experiments/`, `configs/` and the RTPTorrent/Git adapters are unchanged since `dee67d6`, and `tcp rank --project HikariCP --build 72150503 --top 5` still prints the §5.6 output exactly.
- **20 Dec:** Table 2.1 checked against the full texts of 14 of its 16 works; every changed cell rests on a quote matched in the paper (Bertolino et al. and Mehta et al. are behind ACM's bot wall and marked †). Two findings change the positioning: Peng et al. (2020) already evaluate every combination of IR, execution time and failure history, and their CCHIR rule is this fusion with all weights 1; Yaraghi et al. (2023) trained supervised rankers on 7 RTPTorrent projects, titan among them. Ch 2 now claims only that no reviewed study combines a learned failure model with language-neutral R and C under build-level replay that hides sibling jobs. README and showcase claims corrected to match the report: P as an uncalibrated risk score, expanding-window retraining, per-project weight tuning, the naming-rule result, the E7 mid-scenario money ($43.00, not $72.68) and CO₂e (0.77 kg, not 0.72), and the fail-fast assumption. The showcase's 18 module cards named functions that do not exist (and Pydantic, which the project does not use); they were rebuilt from the real code, and every symbol they name now exists in `src/`. Viva deck built: `report/viva_slides.pptx` from `report/slides/build_deck.py` (16 slides incl. 3 backup; text fit checked by font metrics, not yet viewed in PowerPoint).
- **24 Dec:** All 6 commits pushed to `origin/main`. Three product bugs from the 20 Dec showcase review fixed, each with a failing test first: the Action installed `tcp-prioritize` (not on PyPI) and fell back to `pip install -e .` in the caller's repository, so it now installs from its own checkout (`$GITHUB_ACTION_PATH/../../..`), checked by running both steps against a scratch user repository; the pytest plugin and `tcp observe` now both use `test_id_level` from `.tcp/config.yaml` (before, the plugin ranked method-level node ids and `tcp observe` ignored the setting); OSS mode now uses the evaluated `min_failures=10` (was 5). The `your-org/tcp` placeholders in README, CONTRIBUTING, getting-started and the showcase now point to `Sashwath2006/Test-Case-Prioritization`. None of this touches the thesis code or results.

Not done:

- A visual check of `report/viva_slides.pptx` in PowerPoint or Keynote (guide's name goes on slide 1), the 3-minute demo recording, proofreading, and submission (Sun 27 Dec). Figures for E2, E4 and E7 exist in `report/figures/`.

8 Dec cleanup: ruff added (dev dependency and `[tool.ruff]` in `pyproject.toml`, line length 110) and the whole codebase formatted and lint-clean; stale week tags in placeholder docstrings replaced with the module's job and its phase; `build_tables` now keeps `parent_sha` as `None` under pandas 3 too; `TEST_CSV_COLUMNS` shared by the adapter and its test; empty `plugins/` and `demo/` removed (the pytest plugin will live in `integrations/runners/`); `.gitignore` extended; Apache-2.0 `LICENSE` added and declared in `pyproject.toml`.

Tests: 188 tests, all passing on 24 Dec (`make lint test` green; 31 added on 17 Dec for the OSS adapters and `OSSState`, 7 on 24 Dec for the product fixes). Earlier baseline check (8 Dec) noted that XGBoost P-only varies by up to ~0.9 APFD points between macOS (arm64) and Linux (x86); the Mac's runs are the committed CSVs. On macOS XGBoost needs `brew install libomp`. `make lint` is clean.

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
- **10 Dec 2026, Phase 3 (Tickets 1–4) & Gate 3.** `TestCost` uses `median_last_5_s` as default scalar C with job-median cold-start fallback and `NaN`/non-positive clamping (`k` not needed; Welford variance). `TestChange` uses zero-prior shrinkage (`k=2.0`, no positive numerator prior), `max` aggregation over `changed_files`, point-in-time `git cat-file --batch` blob-SHA caching (`ingest/change_context.py`, with missing-commit fallback), and equal-weighted active components (`use_naming_rules=False` by default). `FusionRanker` tunes `(beta, gamma)` over `[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]` and `eps` over `[1e-4, 1e-3, 1e-2]` strictly on validation APFDc. Gate 3 passed; Sashwath approved **GO** for E7.
- **10 Dec 2026, Phase 4 & Gate 4 feature freeze.** E4, E6, `explain.py` + `tcp rank --build <id>`, and E7 (`configs/cost.yaml`, `core/eval/budget.py`) completed and verified; Gate 4 feature freeze locked.
- **11 Dec 2026, Phase 5 report hardening.** Code stays frozen at `dee67d6`; only the report, docs, and the new report-tables script change. Headline statistics use Holm–Bonferroni over a declared 54-test family (`p_r`, `p_c`, `p_r_c` × {`p_only`, `recently_failed`} × {APFD, APFDc, TTFF} × 3 main projects, failing jobs). The language-neutrality claim is narrowed to "naming rules add little on RTPTorrent", not cross-language generalization. P is reported as an uncalibrated risk score; verbatim CLI output keeps its "fail risk" label. Fixes that need code (a zero in the weight grid, saved full grids, per-component R weights, P calibration, timing the Git preprocessing in E7) are future work, not post-freeze changes.
- **11 Dec 2026, Chapters 1–3.** Citations are IEEE-numbered by first appearance across Ch 1–3, with one list in `report/references.md` (Ch 4–7 cite nothing yet). Literature claims rest on each paper's abstract and evaluation setup; Table 2.1 marks a prior-work cell "–" when the sources consulted do not describe it, and the positioning claim is that no reviewed study combines all four criteria, not that the thesis introduces a new signal. Ch 3 records that the 54-test Holm family was fixed while writing the report, after the experiments ran.
- **20 Dec 2026, post-freeze product code.** The 17 Dec product commits stay on `main` (they break the AGENTS.md rule of no product work before submission, but they do not touch any code the results depend on). The thesis freeze check is now `git diff --quiet dee67d6 -- src/tcp/core experiments configs src/tcp/ingest/rtptorrent.py src/tcp/ingest/change_context.py src/tcp/ingest/git_diffs.py`, instead of all of `src/`. Ch 6 names the prototypes as unevaluated. Public docs (README, showcase, dashboard) must not claim more than the report: no calibrated P, no cross-language generalization, savings only under fail-fast CI.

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
