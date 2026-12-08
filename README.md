# Cost-Aware Test Case Prioritization and Selection for CI

Continuous integration (CI) runs a project's whole test suite on every commit. When the suite is large and the failing test sits near the end, developers wait a long time to learn that something broke, and every run spends runner time, money and energy.

This project ranks the tests of each CI job so that the ones most likely to catch the current change's bug run first, cheapest first. It then decides which low-risk tests can be skipped while keeping the long-run miss rate under a target. It is evaluated on real CI histories from the [RTPTorrent](https://doi.org/10.5281/zenodo.3712290) dataset.

> **Status:** work in progress, final year project (B.Tech AI & Data Science, 2026–27). The data pipeline is being built; results will be added here as the experiments run. See [Roadmap](#roadmap).

## How it works

Each test class in a CI job gets three separate scores:

| Signal | Question | How |
| --- | --- | --- |
| **P**: failure probability | Is this test likely to fail? | XGBoost classifier on the test's history (failure rate, recent failures, runs since last failure), retrained on a rolling window |
| **R**: change relevance | Is this test related to what changed? | Past co-failure with the changed files (smoothed), test/source name match (`Foo.java` and `FooTest`), shared package depth |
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
    O --> S["safe selection<br/>adaptive threshold"]
    O -.->|new verdicts| I
```

### Reducing CI cost (planned)

On top of the ranking, the project measures and reduces what CI actually spends:

- **Safe test selection.** Tests run in ranked order and stop when the predicted risk left in the unrun tests falls below a threshold τ. Adaptive conformal inference (ACI) updates τ after every job, so that the long-run share of failing jobs whose failures were all skipped tracks a target such as 5%. Skipped tests are deferred to a periodic full run.
- **Exploration for skipped tests.** Skipped tests produce no results, so the model stops learning about them. A small share of them still runs, and the project measures how much this recovers.
- **Fail-fast savings.** If CI stops at the first failure, a better order ends failing jobs sooner.
- **Cost in money and CO₂.** Saved runner-minutes are converted to money and emissions using configurable rates.
- **Net saving.** The ranker's own overhead (features, scoring, retraining) is subtracted from what it saves.

## Evaluation

All experiments use a **temporal split**: jobs are ordered by `seq`, the first 60% are used for training, the next 10% for validation and the last 30% for testing. Nothing is shuffled, and a feature for a job uses only earlier jobs. A unit test enforces this.

**Metrics**

- **APFD:** how early failures are found, by position in the order
- **APFDc:** the same, weighted by test durations
- **TTFF:** seconds until the first failing test finishes
- **Budget recall:** share of failing tests that finish within 10%, 25% or 50% of the suite's total time
- **Selection metrics:** CI time saved, failing jobs still detected, failures missed
- **Statistics:** Wilcoxon signed-rank test across jobs, with Vargha-Delaney A12 effect size

**Baselines:** original order, random (mean of 10 seeds), shortest-first, recently-failed.

**Experiments**

| # | Question |
| --- | --- |
| E1 | Does the ML failure model beat simple orderings? |
| E2 | What does each signal add? (P → P+R → P+C → P+R+C) |
| E4 | How many failures are caught when CI has only 10/25/50% of the suite's time? |
| E6 | Do the results hold on each project? |
| E7a | How much CI time can be skipped while keeping the miss rate on target? |
| E7b | Does skipping starve the model of labels, and does exploration fix it? |

Every number reported comes from a script: experiments read a YAML file in `configs/experiments/` and write a CSV to `results/`.

## Results

To be added. Tables and figures will be generated from `results/*.csv`.

## Getting started

Requirements: Python 3.11, Git, and enough disk space for the dataset (the archive alone is about 4.1 GB, plus room to unpack it).

```bash
git clone <this-repo-url> tcp
cd tcp
python3.11 -m venv .venv
source .venv/bin/activate
make setup      # pip install -e ".[dev]"
make test       # run the unit tests
```

### Dataset

The project uses **RTPTorrent v1.0** (Zenodo record 3712290, about 4.1 GB). The data is not stored in this repository.

```bash
bash scripts/fetch_rtptorrent.sh   # resumable; checks the MD5 and the zip
```

Unpack it so the layout is:

```
data/raw/rtptorrent/
  HikariCP/HikariCP.csv
  HikariCP/built_commits.csv
  ...
  repo/HikariCP/        (Git repository)
```

Then rank the projects by how suitable they are:

```bash
make survey     # writes results/phase1_survey.csv
```

### Commands

| Command | What it does | Status |
| --- | --- | --- |
| `make setup` | Install the package and dev dependencies | Ready |
| `make test` | Run the unit tests | Ready |
| `make survey` | Check RTPTorrent projects against the data criteria | Ready |
| `make data` | Build the processed tables for the chosen projects | Planned |
| `make experiments` | Run the experiments into `results/` | Planned |
| `make reproduce` | Data and experiments end to end | Planned |
| `tcp rank --build <id>` | Print a job's ranked tests with a one-line reason each, e.g. `rank 3: 62% fail risk, co-failed with 2 changed files, 4 s` | Planned |

## Repository layout

```
configs/        projects.yaml, test-to-source naming rules, experiment configs
data/           raw/, interim/, processed/ (git-ignored)
docs/           PLAN.md (scope and schedule), CONTEXT.md (background and status)
src/tcp/
  ingest/       schema.py (common tables), rtptorrent.py, git_diffs.py
  features/     history.py, change.py, cost.py
  models/       failure_model.py
  fusion/       engine.py
  eval/         metrics.py, budget.py, harness.py, stats.py
  explain/      explain.py
  cli.py        tcp rank --build <id>
scripts/        survey.py, fetch_rtptorrent.sh
experiments/    one script per experiment
results/        CSVs written by scripts and experiments
report/         figures built from results/
tests/          unit tests
```

Some modules are still placeholders; they are filled in phase by phase.

## Roadmap

- [x] Repository scaffold and common data schema
- [x] RTPTorrent ingestion (jobs and test runs, verdict and duration rules)
- [x] Per-commit Git diffs (renames, binary files, root commits)
- [ ] Data feasibility check and join report on the chosen projects
- [ ] Evaluation harness, metrics and baselines (E1)
- [ ] Failure model, change relevance, cost and fusion (E2)
- [ ] Budget curves, per-project results, explanations (E4, E6)
- [ ] Safe selection and cost layer (E7)
- [ ] Report and `make reproduce`

The detailed plan, with gates and dates, is in [`docs/PLAN.md`](docs/PLAN.md).

## Dataset citation

Toni Mattis, Patrick Rein, Falco Dürsch and Robert Hirschfeld. 2020. *RTPTorrent: An Open-source Dataset for Evaluating Regression Test Prioritization.* In Proceedings of the 17th International Conference on Mining Software Repositories (MSR '20). https://doi.org/10.1145/3379597.3387458

Dataset: https://doi.org/10.5281/zenodo.3712290

## Author

Sashwath, B.Tech Artificial Intelligence and Data Science, Sri Ramakrishna Engineering College, Coimbatore. Final year project, 2026–27.
