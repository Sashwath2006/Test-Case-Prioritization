# Cost-Aware Test Case Prioritization (TCP)

> **TCP automatically reorders your test suite so the tests most likely to catch the current bug run first** — using only your CI history and git diffs, no code instrumentation needed. Drop in the GitHub Action in 5 minutes.

Continuous integration runs every test on every commit. When a large suite hides the failing test near the end, developers wait — and every run burns money and energy needlessly. TCP ranks tests by failure probability × change relevance ÷ execution cost so the most informative tests always run first.

Evaluated on **4.1 GB of real CI history** from [RTPTorrent](https://doi.org/10.5281/zenodo.3712290) across three OSS projects (6,006 test jobs). **94.9% APFD** on okhttp · **44.8 hours** of CI time recovered under fail-fast CI · far ahead of random order (Wilcoxon p = 1.3×10⁻³⁵, A12 = 0.97 on okhttp) and on par with the recently-failed heuristic (macro APFDc 84.22% vs 84.18%).

| | |
|---|---|
| **APFD** (okhttp · `p_r`) | **94.9%** — +44.9 pp over random |
| **APFDc** (okhttp · `p_r_c`) | **88.7%** — cost-weighted |
| **Recall @ 25% budget** | **89.8%** of failures with ¼ of suite time |
| **Net CI time saved** | **44.8 hours** across 6,006 jobs |
| **Cost saved (mid scenario)** | **$43.00** · 0.77 kg CO₂e under fail-fast CI |
| **Ranker overhead** | **1.68 runner-minutes** total |
| **Wilcoxon p-value** | **1.3×10⁻³⁵** vs random (okhttp) |
| **Vargha-Delaney A12** | **0.97** — large effect |

📊 [**Interactive Dashboard**](docs/dashboard.html) · 🌐 [**Showcase Page**](docs/showcase.html)

---

## ⚠️ Limitations — Read Before Adopting

The numbers above are real. The caveats below are also real. Know both before wiring this into your CI.

**1. It doesn't clearly beat `recently_failed` after correction.**
After Holm-Bonferroni correction for multiple comparisons, `p_only` does not beat the `recently_failed` heuristic significantly on any of the three projects (all p ≥ 0.05). `recently_failed` = run whatever failed last time first. GitHub Actions, CircleCI, and Buildkite already do this natively. The full `p_r_c` model wins on APFDc and R@25% but not APFD, and only on 2 of 3 projects. On titan, `recently_failed` beats every model arm on APFD.

**2. Cold start: zero benefit for 5–20 runs.**
TCP needs observed CI history to do anything. For the first 5 runs it falls back to co-change + path similarity. For the first 50 runs it has no trained XGBoost model. A new project joining CI will see no APFD improvement for weeks or months.

**3. Dataset is 2007–2016 Java CI only.**
Every number in this README comes from [RTPTorrent](https://doi.org/10.5281/zenodo.3712290) — Java projects from Travis CI, 2007–2016. Modern CI suites (GitHub Actions, parallelized jobs, containers, Python/JS) look different. Cross-language generalization is unvalidated — the thesis shows language-neutral *signals*, not language-neutral *performance*.

**4. No serialized model — slow on large histories.**
Right now `tcp rank` replays all historical builds to reconstruct state. On a project with 500+ CI runs this becomes noticeable. This is a known issue and the top priority for v0.1.

**5. 99.3% of net time saved comes from `p_only` alone.**
R and C add a combined 0.7% of the total CI time saved. The expensive BM25 + co-change signal (R) produces most of the latency overhead (21.8 ms vs 0.33 ms for `p_only`). If you are cost-constrained, `p_only` is nearly as good and 66× faster.

---

## Table of Contents

- [How it works](#how-it-works)
- [Quick Start — Any Repository (5 min)](#quick-start--any-repository-5-min)
  - [1. Install](#1-install)
  - [2. Initialise](#2-initialise)
  - [3. Record CI runs](#3-record-ci-runs)
  - [4. Rank your tests](#4-rank-your-tests)
  - [5. pytest plugin](#5-pytest-plugin)
  - [6. GitHub Action (drop-in CI)](#6-github-action-drop-in-ci)
- [Research Setup — RTPTorrent](#research-setup--rptorrent)
- [Results](#results)
- [Limitations](#️-limitations--read-before-adopting)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [Citation](#citation)

---

## How it works

Each test class in a CI job receives three scores:

| Signal | Question | Method |
|---|---|---|
| **P** — failure probability | Is this test likely to fail? | XGBoost on per-test history (failure rate, recency, runs since last failure); expanding-window retraining every 50 jobs |
| **R** — change relevance | Is this test related to what changed? | Co-change (file edit history), BM25 text similarity of the diff to test code, co-failure — language-neutral, no instrumentation |
| **C** — execution cost | How expensive is this test? | Mean + median (last 5 runs) + variance of duration |

The fusion formula ranks tests in descending order of score:

```
score(t) = α · log P(t) + β · log(ε + R(t)) − γ · log C(t)
```

α, β, γ are tuned on a held-out **validation window only**. Each signal is an independent module — any can be zeroed out for the ablation experiments.

```mermaid
flowchart LR
    A["CI history<br/>JUnit XML / pytest JSONL / CSV"] --> I["ingest"]
    B["Git diffs<br/>per commit"] --> I
    I --> P["P: XGBoost<br/>failure model"]
    I --> R["R: BM25 +<br/>co-change"]
    I --> C["C: cost<br/>estimator"]
    P --> F["fusion engine<br/>score(t)"]
    R --> F
    C --> F
    F --> O["ranked test list"]
    O --> E["CI runs faster<br/>bugs found earlier"]
    O -.->|new verdicts| I
```

---

## Quick Start — Any Repository (5 min)

TCP is designed for **any CI system** and **any language**: it needs only test reports and a git history, with no code changes or instrumentation. The thesis evaluation covers Java projects only.

### 1. Install

```bash
pip install tcprio
# macOS only — XGBoost needs OpenMP:
brew install libomp
```

Or from source:

```bash
git clone https://github.com/Sashwath2006/Test-Case-Prioritization.git
cd Test-Case-Prioritization
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Initialise

Creates `.tcp/config.yaml` in your project root. Run once per repository.

```bash
cd my-project
tcp init --project my-project
# Options:
#   --granularity class|method   (default: class)
#   --alpha 1.0 --beta 1.0 --gamma 0.1
```

### 3. Record CI runs

Feed TCP your existing test reports after every CI job. It accumulates history in `.tcp/`.

**JUnit XML** (Maven Surefire, Gradle, pytest `--junit-xml`, Jest):
```bash
tcp observe --reports ./test-reports/ --format junit
# Options:
#   --commit <sha>          (auto-detected from git if omitted)
#   --job-id <n>            (auto-incremented if omitted)
#   --project my-project
```

**pytest `--report-log` (JSONL)**:
```bash
pytest --report-log results.jsonl tests/
tcp observe --reports results.jsonl --format pytest-json
```

**Generic CSV** (any CI system):
```bash
# Columns: test_id, failed, skipped, duration_s
tcp observe --reports results.csv --format csv \
    --test-id-col name --failed-col status
```

After ~10 jobs TCP has enough history to rank meaningfully. After 50 it retrains XGBoost automatically.

### 4. Rank your tests

```bash
# Print ranked order (stdout, one test ID per line)
tcp rank

# Rank using reports from the current build (observe + rank in one step)
tcp rank --reports ./test-reports/ --format junit

# Output as JSON for CI scripting
tcp rank --json

# Top N only
tcp rank --top 50

# See per-test scores and reasons
tcp rank --explain
```

Example output:
```
1  com.example.AuthTest          p=0.84  r=0.71  c=1.2s  score=2.31
2  com.example.PaymentFlowTest   p=0.76  r=0.65  c=0.9s  score=2.18
3  com.example.UserServiceTest   p=0.61  r=0.42  c=0.5s  score=1.94
...
```

### 5. pytest plugin

Install TCP once; it auto-registers as a pytest plugin.

```bash
# Reorder collection only (fastest, no history written)
pytest --tcp --tcp-history .tcp/ tests/

# Reorder AND record this run's results automatically
pytest --tcp --tcp-history .tcp/ --tcp-observe tests/
```

Add to `pytest.ini` to make it permanent:
```ini
[pytest]
addopts = --tcp --tcp-history .tcp/ --tcp-observe
```

### 6. GitHub Action (drop-in CI)

Create `.github/workflows/test.yml`:

```yaml
name: Test

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      # 1. Run your existing test step, produce JUnit XML
      - name: Run tests
        run: mvn test   # or: pytest --junit-xml=test-results.xml

      # 2. TCP — observe + rank in one action
      - uses: Sashwath2006/Test-Case-Prioritization/.github/actions/tcp-action@main
        with:
          reports-dir: target/surefire-reports   # or test-results.xml
          report-format: junit
          history-dir: .tcp
          output-file: tcp-order.txt

      # 3. Next run: pass tcp-order.txt to your test runner to reorder
      - name: Show ranked order
        run: cat tcp-order.txt
```

The action caches `.tcp/` using `actions/cache` so history persists across runs. Full inputs:

| Input | Default | Description |
|---|---|---|
| `reports-dir` | — | Directory or file of test reports |
| `report-format` | `junit` | `junit` · `pytest-json` · `csv` |
| `history-dir` | `.tcp` | Where history is stored (also cached) |
| `output-file` | `tcp-order.txt` | Ranked test list output path |
| `output-format` | `text` | `text` or `json` |
| `commit` | *(auto)* | Override git SHA |

---

## Research Setup — RTPTorrent

For reproducing the thesis experiments on the full RTPTorrent dataset.

**Requirements:** Python 3.11, Git, ~6 GB disk. macOS: `brew install libomp`.

```bash
git clone <this-repo-url> tcp
cd tcp
python3.11 -m venv .venv && source .venv/bin/activate
make setup      # pip install -e ".[dev]"
make test       # 188 unit tests, should be green
```

### Dataset

RTPTorrent v1.0 (Zenodo 3712290, 4.1 GB). Not stored in this repo.

```bash
bash scripts/fetch_rtptorrent.sh          # download (resumable, MD5-verified)
python scripts/extract_rtptorrent.py      # unpack into data/raw/rtptorrent/
python scripts/build_data.py              # build data/processed/<project>/{jobs,test_runs}.parquet
python scripts/join_report.py             # Gate 1 checks → results/phase1_join_report.md
make survey                               # compare all projects → results/phase1_survey.csv
```

### Commands

| Command | What it does |
|---|---|
| `make setup` | Install package + dev dependencies |
| `make test` | Run 188 unit tests |
| `make lint` / `make format` | Check / fix style (ruff) |
| `make clean` | Remove caches (never touches `data/` or `results/`) |
| `make survey` | Check RTPTorrent projects against data criteria |
| `make data` | Build processed tables for chosen projects |
| `make experiments` | Run E1, E2, E4, E6, E7 → `results/` |
| `make reproduce` | End-to-end: data + all experiments |
| `tcp rank --build <id>` | Print a build's ranked tests with reasons |
| `tcp init` | Initialise OSS mode in any repo |
| `tcp observe` | Record a CI run from test reports |
| `tcp rank --reports` | Observe + rank in one step |

---

## Results

Evaluated on the **30% temporal test split** (`split_by: eligible`, minimum 6 test classes per job) across three RTPTorrent projects. Temporal split: 60% train / 10% validation / 30% test, cut between builds, never shuffled. All numbers come from `results/e1_baselines.csv`, `results/e2_ablation.csv`, `results/e4_budget.csv`, `results/e6_projects.csv`, `results/e7_cost.csv`.

### E1 — APFD vs Baselines

| Ranker | okhttp APFD% | cloudify APFD% | titan APFD% | okhttp APFDc% |
|---|---:|---:|---:|---:|
| Original CI order | 55.1 | 15.0 | 17.1 | 55.3 |
| Random (mean 10 seeds) | 50.0 | 49.1 | 52.0 | 49.8 |
| Shortest-first | 10.8 | 11.4 | 20.9 | 60.8 |
| Matrix-Naive (prior work) | 79.3 | 73.6 | 42.0 | 74.0 |
| Matrix-Cond-Prob (prior work) | 75.1 | 68.6 | 28.3 | 70.9 |
| Recently-failed | 92.8 | 92.5 | 78.3 | 87.6 |
| **p_only (ours)** | **93.9** | **94.5** | **77.6** | **88.0** |
| **p_r (ours)** | **94.9** | **97.4** | **77.8** | 87.3 |
| **p_r_c (ours)** | 92.0 | 97.4 | 77.1 | **88.7** |
| Optimal (ceiling) | 98.9 | 99.0 | 97.4 | 95.2 |

Statistical significance (p_only vs random, okhttp):
- **Wilcoxon p = 1.3×10⁻³⁵** · **A12 = 0.97 (large)** · 215 jobs

### E2 — Signal Ablation (okhttp, failing jobs)

| Ranker | APFD% | APFDc% | TTFF s | R@10% | R@25% | R@50% | p95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recently-failed | 92.9 | 87.6 | 21.5 | 20.9 | 88.1 | 93.0 | 0.02 ms |
| p_only | 93.9 | 88.0 | 20.6 | 20.0 | 88.4 | 94.9 | 0.33 ms |
| p_r | **94.9** | 87.3 | 21.3 | 17.2 | 86.0 | 94.4 | 3.24 ms |
| p_c | 92.7 | 88.5 | 20.1 | 20.9 | 89.3 | 95.3 | 0.97 ms |
| **p_r_c (full)** | 92.0 | **88.7** | **20.0** | 20.5 | **89.8** | **95.8** | 21.8 ms |
| Optimal (ceiling) | 98.9 | 95.2 | 12.1 | 34.4 | 99.5 | 100.0 | — |

### E4 — Failure Recall by Time Budget (okhttp)

| Ranker | R@10% | R@25% | R@50% | AUC 5–100% |
|---|---:|---:|---:|---:|
| Original CI | 0.0 | 10.2 | 68.8 | 53.6 |
| Random | 4.7 | 25.0 | 46.6 | 47.7 |
| Recently-failed | 20.9 | 88.1 | 93.0 | 86.2 |
| p_only | 20.0 | 88.4 | 94.9 | 86.6 |
| p_r | 17.2 | 86.0 | 94.4 | 86.0 |
| **p_r_c (ours)** | 20.5 | **89.8** | **95.8** | **87.3** |
| Optimal (ceiling) | 34.4 | 99.5 | 100.0 | 93.8 |

### E6 — Cross-Project Generalization

| Project | Ranker | APFD% | APFDc% | TTFF s | R@25% | Net min saved | Net USD (mid) |
|---|---|---:|---:|---:|---:|---:|---:|
| **okhttp** (215 jobs) | recently_failed | 92.9 | 87.6 | 21.5 | 88.1 | 144.6 | $2.31 |
| | **p_r (ours)** | **94.9** | 87.3 | 21.3 | 86.0 | 144.5 | $2.31 |
| | **p_r_c (ours)** | 92.0 | **88.7** | **20.0** | **89.8** | **149.0** | **$2.38** |
| | optimal (ceiling) | 98.9 | 95.2 | 12.1 | 99.5 | 178.3 | $2.85 |
| **cloudify** (149 jobs) | recently_failed | 92.5 | 88.8 | 12.8 | 85.2 | 193.8 | $3.10 |
| | **p_r (ours)** | **97.4** | **93.1** | **10.3** | **89.3** | **199.3** | **$3.19** |
| | **p_r_c (ours)** | 97.4 | 93.1 | 10.3 | 89.3 | 199.3 | $3.19 |
| | optimal (ceiling) | 99.0 | 96.0 | 7.5 | 94.6 | 206.8 | $3.31 |
| **titan** (76 jobs) | recently_failed | **78.3** | **76.2** | 695.5 | **73.9** | 2066.7 | $33.07 |
| | **p_r (ours)** | 77.8 | 71.0 | **480.1** | 60.1 | **2339.5** | **$37.43** |
| | **p_r_c (ours)** | 77.1 | 71.0 | 480.1 | 60.1 | 2339.4 | $37.43 |
| | optimal (ceiling) | 97.4 | 96.9 | 97.1 | 97.4 | 2824.6 | $45.19 |

Adding the optional Java naming rules changes APFD by at most 0.05 points on these projects (okhttp: 94.93% without vs 94.88% with; cloudify: 97.44% vs 97.48%; titan: 77.75% both). The rules fire on only 0.34–1.81% of runs, so this shows the language-neutral signals do not depend on them; it does not show generalization to other languages. On titan, recently-failed beats every model arm on APFD and APFDc, and the TTFF lead of p_r/p_r_c is not statistically significant (p ≥ 0.73).

### E7 — CI Cost Report

**Total across all three gate projects (p_r_c):**
- Net runner-minutes saved: **2,687.8 min (44.8 hours)**
- Net cost saved: **$43.00** mid scenario ($21.50–$86.01 low–high)
- Net CO₂ saved: **0.77 kg CO₂e** mid scenario (0.13–1.94 kg low–high)
- History does most of the work: p_only alone nets 2,669.9 min (99.3%), recently-failed 2,405.1 min; titan contributes 87%
- Ranker overhead total: **1.68 runner-minutes** across all 6,006 test-split jobs
- Break-even fail rate: **0.0002%–0.046%** vs observed **5.9%–18.45%**. All savings assume CI stops at the first failing test; the overhead covers scoring and retraining, not the Git preprocessing

| Project | Scenario | Net min saved | Net USD | Net kg CO₂e | Break-even fail% |
|---|---|---:|---:|---:|---:|
| okhttp | low / mid / high | 149.0 | $1.19/$2.38/$4.77 | 0.0075/0.0425/0.107 | 0.046% |
| cloudify | low / mid / high | 199.3 | $1.59/$3.19/$6.38 | 0.010/0.057/0.144 | 0.019% |
| titan | low / mid / high | 2339.4 | $18.72/$37.43/$74.86 | 0.117/0.667/1.68 | 0.000% |

Cost scenarios: low = $0.008/min · 20 W · 150 gCO₂e/kWh | mid = $0.016/min · 45 W · 380 g | high = $0.032/min · 90 W · 480 g.

---

## Repository layout

```
configs/           projects.yaml, naming rules, experiment YAML configs
data/              raw/, interim/, processed/ (git-ignored)
docs/              PLAN.md, CONTEXT.md, ARCHITECTURE.md, PRODUCT.md
                   dashboard.html (reviewer dashboard)
                   showcase.html  (interactive project webpage)
                   getting-started.md
src/tcp/
  core/            language-neutral; imports nothing from ingest/ or integrations/
    schema.py      the data contract (Job, Run types)
    signals/       history.py (P) · change.py (R) · cost.py (C)
    models/        failure_model.py (XGBoost, expanding window)
    fusion/        engine.py (FusionRanker, FusionWeights)
    policy/        order, fail-fast, select
    explain/       explain.py (per-test reasons)
    eval/          metrics.py · harness.py · budget.py · stats.py
  ingest/          input adapters:
    rtptorrent.py  RTPTorrent dataset adapter
    git_diffs.py   git diff --numstat per commit
    junit_xml.py   JUnit XML (Surefire · Gradle · pytest · Jest)
    pytest_json.py pytest --report-log JSONL
    generic_csv.py bring-your-own CSV
    change_context.py  change signal computation
  integrations/
    cli.py         tcp rank · tcp init · tcp observe (entry point)
    oss_state.py   OSSState — .tcp/ disk layout, observe(), rank()
    runners/
      pytest_plugin.py  --tcp / --tcp-history / --tcp-observe
scripts/           survey.py · fetch_rtptorrent.sh · build_data.py
experiments/       one script per experiment (e1_baselines.py … e7_cost.py)
results/           CSVs + markdown summaries written by experiments
report/            figures built from results/
tests/             188 unit tests
.github/actions/tcp-action/  GitHub Action (action.yml)
CONTRIBUTING.md    contributor guide
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the full guide. Quick summary:

```bash
# Fork + clone
git clone https://github.com/Sashwath2006/Test-Case-Prioritization.git
cd Test-Case-Prioritization && python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Always green before pushing
make lint && make test

# Adding a new ingest adapter?
# 1. Create src/tcp/ingest/<format>.py
# 2. Implement parse_report_*() → list[dict]
# 3. Add tests in tests/test_<format>.py
# 4. Wire into cli.py observe --format <format>
```

---

## Roadmap

- [x] Repository scaffold and common data schema
- [x] RTPTorrent ingestion (jobs + test runs, verdict and duration rules)
- [x] Per-commit Git diffs (renames, binary files, root commits)
- [x] Language-neutral core separated from dataset adapters and entry points
- [x] Data feasibility check and join report on the chosen projects
- [x] Evaluation harness, metrics and baselines (E1)
- [x] Failure model, change relevance, cost and fusion (E2)
- [x] Budget curves, per-project results, explanations (E4, E6, `tcp rank`)
- [x] Cost report: fail-fast savings, money and CO₂ (E7)
- [x] `make reproduce` pipeline across E1–E7
- [x] JUnit XML · pytest JSONL · generic CSV ingest adapters
- [x] OSS mode: `tcp init` / `tcp observe` / `tcp rank --reports`
- [x] pytest plugin (`--tcp`, `--tcp-history`, `--tcp-observe`)
- [x] GitHub Action (`.github/actions/tcp-action/`)
- [x] 188 unit tests (all green)
- [ ] Report figures and thesis write-up
- [ ] PyPI release

The detailed plan is in [`docs/PLAN.md`](docs/PLAN.md); the architecture is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the release plan in [`docs/PRODUCT.md`](docs/PRODUCT.md).

---

## Citation

If you use this work in research, please cite:

```bibtex
@mastersthesis{tcp2027,
  title   = {Cost-Aware Test Case Prioritization and Selection for Continuous Integration},
  author  = {Sashwath},
  school  = {Sri Ramakrishna Engineering College, Coimbatore},
  year    = {2027},
  note    = {B.Tech AI \& Data Science, Final Year Project}
}
```

**Dataset:**
```bibtex
@inproceedings{Mattis2020RTPTorrent,
  title     = {{RTPTorrent}: An Open-source Dataset for Evaluating Regression Test Prioritization},
  author    = {Mattis, Toni and Rein, Patrick and D{\"u}rsch, Falco and Hirschfeld, Robert},
  booktitle = {Proceedings of the 17th International Conference on Mining Software Repositories},
  year      = {2020},
  doi       = {10.1145/3379597.3387458}
}
```

Dataset: https://doi.org/10.5281/zenodo.3712290

---

## Licence

Apache License 2.0 — see [`LICENSE`](LICENSE).
