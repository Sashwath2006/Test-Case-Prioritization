# Cost-Aware Test Case Prioritization and Selection for CI

Continuous integration (CI) runs a project's whole test suite on every commit. When the suite is large and the failing test sits near the end, developers wait a long time to learn that something broke, and every run spends runner time, money and energy.

This project ranks the tests of each CI job so that the ones most likely to catch the current change's bug run first, cheapest first. It also measures what that saves in CI time, money and energy, and works from signals every repository has, so it is not tied to one language. It is evaluated on real CI histories from the [RTPTorrent](https://doi.org/10.5281/zenodo.3712290) dataset.

> **Status:** feature freeze reached (Gate 4 passed, Dec 2026), final year project (B.Tech AI & Data Science, 2026–27). All core modules and thesis experiments (E1, E2, E4, E6, E7) are implemented and verified; report chapters and viva preparation are in progress. See [Results](#results) and [Roadmap](#roadmap).

## How it works

Each test class in a CI job gets three separate scores:

| Signal | Question | How |
| --- | --- | --- |
| **P**: failure probability | Is this test likely to fail? | XGBoost classifier on the test's history (failure rate, recent failures, runs since last failure), retrained on an expanding window every 50 jobs |
| **R**: change relevance | Is this test related to what changed? | How often the test and the changed files were edited together in past commits (co-change), text similarity between the diff and the test code (BM25), and past co-failure. No language-specific rules needed |
| **C**: execution cost | How long does it take? | Mean duration, median of the last 5 runs, variance |

A fusion formula combines them, and the tests run in descending order of score:

```
score(t) = α · log P(t) + β · log(ε + R(t)) − γ · log C(t)
```

α, β and γ are tuned on a validation window only. P, R and C live in separate modules, so any of them can be switched off. That makes the ablation possible: it shows what each signal adds on its own.

```mermaid
flowchart LR
    A["RTPTorrent CSVs<br/>verdicts and durations"] --> I["ingest"]
    B["Project Git repo<br/>diffs per commit"] --> I
    I --> P["P: failure model"]
    I --> R["R: change relevance"]
    I --> C["C: cost"]
    P --> F["fusion engine"]
    R --> F
    C --> F
    F --> O["ranked tests"]
    O --> E["evaluation<br/>APFD, APFDc, TTFF"]
    O --> S["cost report<br/>minutes, money, CO₂"]
    O -.->|new verdicts| I
```

### Reducing CI cost (planned)

On top of the ranking, the project measures what CI actually spends and saves:

- **Fail-fast savings.** If CI stops at the first failure, a better order ends failing jobs sooner.
- **Cost in money and CO₂.** Saved runner-minutes are converted to money and emissions using configurable rates.
- **Net saving.** The ranker's own overhead (features, scoring, retraining) is subtracted from what it saves.

Later releases add **safe test selection**: skipping low-risk tests while adaptive conformal inference keeps the long-run share of missed failing jobs at a target such as 5%, with a little exploration so the model keeps learning about skipped tests. See [`docs/PRODUCT.md`](docs/PRODUCT.md).

## Evaluation

All experiments use a **temporal split**: jobs are grouped into builds and kept in time order; the first part holds 60% of the failing jobs (training), the next 10% (validation) and the last 30% (testing), cutting only between builds. Failures cluster early in a project's life, so counting failing jobs rather than builds keeps enough of them to test on. Nothing is shuffled. The replay harness shows a ranker only what is known before the tests run, and lets it learn from a build only after the build is scored, so no job learns from its own outcome or a sibling job's.

**Metrics**

- **APFD:** how early failures are found, by position in the order
- **APFDc:** the same, weighted by test durations
- **TTFF:** seconds until the first failing test finishes
- **Budget recall:** share of failing tests that finish within 10%, 25% or 50% of the suite's total time
- **Selection metrics:** CI time saved, failing jobs still detected, failures missed
- **Statistics:** Wilcoxon signed-rank test across jobs, with Vargha-Delaney A12 effect size

**Baselines:** original order, random (mean of 10 seeds), shortest-first, recently-failed, the matrix-naive and matrix-conditional-prob orders RTPTorrent publishes, and the optimal order as a ceiling.

**Experiments**

| # | Question |
| --- | --- |
| E1 | Does the ML failure model beat simple orderings? |
| E2 | What does each signal add? (P → P+R → P+C → P+R+C) |
| E4 | How many failures are caught when CI has only 10/25/50% of the suite's time? |
| E6 | Do the results hold on each project? |
| E7 | How much CI time, money and CO₂ does a better order save, net of the ranker's own cost? |

Every number reported comes from a script: experiments read a YAML file in `configs/experiments/` and write a CSV to `results/`.

## Results

Evaluated on the 30% temporal test split (`split_by: eligible`, minimum 6 test classes per job) across the three Gate 1 projects (`okhttp`: 215 failing / 3,070 total test jobs; `cloudify`: 149 / 2,524; `titan`: 76 / 412). All numbers below come directly from [`results/e6_projects.csv`](results/e6_projects.csv) and [`results/e7_cost.csv`](results/e7_cost.csv):

| Project | Ranker | APFD % | APFDc % | TTFF s | R@25% | Net Fail-Fast Saved (min) | Net USD (mid) | Net kg CO₂e (mid) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **okhttp** | `original` | 55.09 | 55.34 | 61.8 | 10.2 | — | — | — |
| | `recently_failed` | 92.85 | 87.59 | 21.5 | 88.1 | 144.6 | \$2.31 | 0.0412 |
| | `p_only` | 93.85 | 87.97 | 20.6 | 88.4 | 147.1 | \$2.35 | 0.0419 |
| | `p_r` | **94.93** | 87.31 | 21.3 | 86.0 | 144.5 | \$2.31 | 0.0412 |
| | `p_r_c` | 92.04 | **88.67** | **20.0** | **89.8** | **149.0** | **\$2.38** | **0.0425** |
| **cloudify** | `original` | 15.04 | 12.30 | 90.8 | 0.0 | — | — | — |
| | `recently_failed` | 92.49 | 88.78 | 12.8 | 85.2 | 193.8 | \$3.10 | 0.0552 |
| | `p_only` | 94.47 | 91.86 | 11.0 | 88.3 | 197.6 | \$3.16 | 0.0563 |
| | `p_r` | **97.44** | **93.06** | **10.3** | **89.3** | **199.3** | **\$3.19** | **0.0568** |
| | `p_r_c` | 97.40 | 93.05 | **10.3** | **89.3** | **199.3** | **\$3.19** | **0.0568** |
| **titan** | `original` | 17.11 | 20.80 | 2327.1 | 3.9 | — | — | — |
| | `recently_failed` | **78.26** | **76.17** | 695.5 | **73.9** | 2,066.7 | \$33.07 | 0.5890 |
| | `p_only` | 77.64 | 70.82 | 491.4 | 60.1 | 2,325.1 | \$37.20 | 0.6627 |
| | `p_r` | **77.75** | **70.98** | **480.1** | 60.1 | **2,339.5** | **\$37.43** | **0.6668** |
| | `p_r_c` | 77.06 | 70.95 | **480.1** | 60.1 | 2,339.4 | **\$37.43** | 0.6667 |

- **Language-neutral `R` vs. Java naming rules (`results/e2_ablation.csv`):** Language-neutral `p_r` matches or slightly outperforms Java-specific regex naming rules on every project (`okhttp`: 94.93% vs 94.88% APFD; `cloudify`: 97.44% vs 97.48%; `titan`: 77.75% vs 77.75%).
- **Overhead vs. savings (`results/e7_cost.csv`):** Charging per-job inference (`0.61–6.41 ms/job`) plus amortized XGBoost retraining (`0.15–0.73 s/fit`) across all `6,006` test-split jobs totals just `1.68` runner-minutes for `p_r_c`, yielding **2,687.8 net runner-minutes saved (~44.8 hours)** over the original CI order (break-even fail rate `0.0002%–0.046%` vs. observed `5.9%–18.45%`).

## Getting started

Requirements: Python 3.11, Git, and enough disk space for the dataset (the archive alone is about 4.1 GB, plus room to unpack it). On macOS, XGBoost also needs the OpenMP runtime: `brew install libomp`.

```bash
git clone <this-repo-url> tcp
cd tcp
python3.11 -m venv .venv
source .venv/bin/activate
make setup      # pip install -e ".[dev]"
make test       # run the unit tests
```

### Dataset

The project uses **RTPTorrent v1.0** (Zenodo record 3712290, 4.1 GB). The data is not stored in this repository.

```bash
bash scripts/fetch_rtptorrent.sh          # download; resumable; checks the MD5 and the zip
python scripts/extract_rtptorrent.py      # unpack the parts used (~1.1 GB) into data/raw/rtptorrent/
python scripts/build_data.py              # build data/processed/<project>/{jobs,test_runs}.parquet
python scripts/join_report.py             # Gate 1 checks -> results/phase1_join_report.md
make survey                               # compare all projects -> results/phase1_survey.csv
```

The projects come from `configs/projects.yaml`. `build_data.py` runs `git diff --numstat` on every built commit the first time (a few minutes) and caches the result in `data/interim/`.

### Commands

| Command | What it does | Status |
| --- | --- | --- |
| `make setup` | Install the package and dev dependencies | Ready |
| `make test` | Run the unit tests | Ready |
| `make lint` / `make format` | Check / fix style and import order (ruff) | Ready |
| `make clean` | Remove caches and build leftovers (never touches `data/` or `results/`) | Ready |
| `make survey` | Check RTPTorrent projects against the data criteria | Ready |
| `make data` | Build the processed tables for the chosen projects | Ready |
| `make experiments` | Run E1, E2, E4, E6, and E7 into `results/` | Ready |
| `make reproduce` | Data and experiments end to end | Ready |
| `tcp rank --build <id>` | Print a build's ranked tests with one-line reasons (`--project`, `--job`, `--top`, `--json`) | Ready |

## Repository layout

```
configs/          projects.yaml, optional naming rules, experiment configs
data/             raw/, interim/, processed/ (git-ignored)
docs/             PLAN.md, CONTEXT.md, ARCHITECTURE.md, PRODUCT.md
src/tcp/
  core/           language-neutral; imports nothing from ingest/ or integrations/
    schema.py     the data contract
    signals/      history.py (P), change.py (R), cost.py (C)
    models/       failure_model.py
    fusion/       engine.py
    policy/       order, fail-fast, select
    explain/      explain.py
    eval/         metrics.py, harness.py, budget.py, stats.py
  ingest/         input adapters: rtptorrent.py, git_diffs.py, junit_xml.py
  integrations/   cli.py (tcp rank --build <id>), runners/
scripts/          survey.py, fetch_rtptorrent.sh
experiments/      one script per experiment
results/          CSVs written by scripts and experiments
report/           figures built from results/
tests/            unit tests, including test_layers.py (keeps core independent)
```

Some modules are still placeholders; they are filled in phase by phase. The layering is explained in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Roadmap

- [x] Repository scaffold and common data schema
- [x] RTPTorrent ingestion (jobs and test runs, verdict and duration rules)
- [x] Per-commit Git diffs (renames, binary files, root commits)
- [x] Language-neutral core separated from dataset adapters and entry points
- [x] Data feasibility check and join report on the chosen projects
- [x] Evaluation harness, metrics and baselines (E1)
- [x] Failure model, change relevance, cost and fusion (E2)
- [x] Budget curves, per-project results, explanations (E4, E6, `tcp rank`)
- [x] Cost report: fail-fast savings, money and CO₂ (E7)
- [x] `make reproduce` pipeline across E1–E7
- [ ] Report figures and thesis write-up
- [ ] Open-source release for any repository: CLI, GitHub Action, pytest plugin

The detailed plan, with gates and dates, is in [`docs/PLAN.md`](docs/PLAN.md); the design is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and the release plan in [`docs/PRODUCT.md`](docs/PRODUCT.md).

## Dataset citation

Toni Mattis, Patrick Rein, Falco Dürsch and Robert Hirschfeld. 2020. *RTPTorrent: An Open-source Dataset for Evaluating Regression Test Prioritization.* In Proceedings of the 17th International Conference on Mining Software Repositories (MSR '20). https://doi.org/10.1145/3379597.3387458

Dataset: https://doi.org/10.5281/zenodo.3712290

## Licence

Apache License 2.0, see [`LICENSE`](LICENSE). Copyright 2026 Sashwath.

## Author

Sashwath, B.Tech Artificial Intelligence and Data Science, Sri Ramakrishna Engineering College, Coimbatore. Final year project, 2026–27.
