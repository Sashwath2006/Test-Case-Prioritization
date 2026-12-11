# Architecture

How the code is organised, the data it passes around, and the decisions behind it. Written Tue 8 Dec 2026. Read with [`PLAN.md`](PLAN.md) (what gets built when), [`PRODUCT.md`](PRODUCT.md) (how it ships) and [`CONTEXT.md`](CONTEXT.md) (status and history).

One idea drives the design: **the thesis and the product share one core.** The RTPTorrent experiments and a future user's CI run go through the same signals, fusion and policy code. Only the input adapters and the entry points differ. So the thesis numbers are the product's benchmark, and anything built for the thesis lands where the product needs it.

## Layers

```
src/tcp/
  core/            language- and dataset-neutral; imports nothing from the other layers
    schema.py      the data contract every adapter writes
    signals/       history.py (features for P), change.py (R), cost.py (C)
    models/        failure_model.py (P), ranker.py (learned fusion, stretch)
    fusion/        engine.py: P, R, C → one score per test
    policy/        order (never skips) · fail-fast · select (time or miss-rate budget)
    explain/       one reason line per test
    eval/          metrics.py, harness.py (temporal replay), budget.py, stats.py
  ingest/          input adapters: rtptorrent.py, git_diffs.py, junit_xml.py (store.py in v0.1)
  integrations/    cli.py and runners/ (generic, pytest, Jest, JUnit 5)
experiments/, scripts/, configs/experiments/    research layer: thesis experiments on RTPTorrent
```

**Dependency rule:** `integrations` → `ingest` → `core`, never upwards. `core` imports no other `tcp` layer. [`tests/test_layers.py`](../tests/test_layers.py) enforces this on every `make test`.

The input layer keeps the name `ingest` rather than `io`, to avoid confusion with Python's standard `io` module. The research layer is not a package: experiments are scripts that import `tcp.core` and `tcp.ingest`.

## Data model

Today (thesis), `core/schema.py` defines two tables, and every adapter writes exactly these columns:

- `jobs`: one row per CI job, ordered by `seq`, with its commit and diff summary.
- `test_runs`: one row per (job, test), with verdict and duration.

For the product (v0.1) the same contract generalises to:

```
Run         run_id, seq, commit, parent, branch, source (ci | local | rtptorrent)
TestResult  run_id, test_id, verdict (pass | fail | error | skip), duration_s
Change      commit, path, added, deleted, status (A | M | D | R)
Test        test_id, path, suite
derived     TestStats (per-test history) · CoChange (file → test counts) · TextIndex (BM25 over test files)
```

`jobs` maps to `Run` and `test_runs` to `TestResult`. Renaming happens after the thesis, together with `tests/test_schema.py` and `PLAN.md`, as `AGENTS.md` requires for any schema change.

**Test identity.** A test is identified by its **repo-relative test file path** (a test class in Java). JUnit XML names tests differently per framework (pytest module paths, Jest file paths, Surefire class names), so each report reader has a small mapper to the file path. RTPTorrent already reports at class level.

## Signals

Each signal returns a score per test, can explain itself, and can be switched off in config. Switching signals off is how the E2 ablation runs.

**P, failure probability.** A cold-start ladder:

1. No history: a neutral prior.
2. A few runs: a recency-weighted failure rate (the "recently failed" idea).
3. Enough failing runs: a gradient-boosted classifier on history features, retrained on an expanding window (every 50 jobs in the thesis).

**R, change relevance.** Built only from things every repo has, so it works in any language:

- Co-change: how often a test file and the changed files were edited in the same commits (from `git log`, smoothed).
- Text similarity: BM25 between the diff text and each test file's text.
- Co-failure: how often the test failed in past jobs that touched the changed files (needs history).
- Path similarity: shared tokens and package depth between test and changed paths.
- Optional extras: per-language naming rules (`configs/naming/*.yaml`) and code embeddings.

**C, execution cost.** Mean duration, median of the last 5 runs and variance, from test reports. Without reports, a neutral value.

## Fusion

The default is an explicit formula, tuned on the validation window only:

```
score(t) = α · log P(t) + β · log(ε + R(t)) − γ · log C(t)
```

A learned ranker (pairwise gradient boosting) is a stretch option, not the default, because the formula is explainable and tunes with three numbers.

## Policies and guardrails

| Policy | What it does | Risk |
| --- | --- | --- |
| `order` | runs every test, highest score first | none: nothing is skipped |
| `failfast` | `order`, and CI stops at the first failure | none for correctness |
| `select` | stops when the time budget is spent or the predicted risk left falls below τ | can miss a failure; τ can be tuned by ACI |

Guardrails apply to every policy: an always-run list; run everything when build or config files change; a full run on the main branch or nightly; a maximum skip ratio; and **fail-open** (if the tool errors, the full suite runs).

The default mode for a new install is `order`.

## One CI run

```
before tests:  restore store → diff(base..head) → signals → fusion → policy → plan.json → runner adapter
after tests:   read JUnit XML → update store (stats, durations, co-failure, co-change) → retrain? → summary → save store
```

- Base commit: for a pull request, the merge-base with the target branch; for a push, the last commit with recorded results.
- Store: Parquet files during the thesis; one SQLite file per repo and branch in the product, kept between CI runs with the CI cache and rebuilt from `git log` if lost.

## Evaluation and simulate

`core/eval/harness.py` replays a project's history in `seq` order: for each job it ranks the tests using only earlier jobs, then scores the order with APFD, APFDc, TTFF and budget recall. The thesis experiments (E1, E2, E4, E6, E7) are this replay over RTPTorrent. In the product, the same replay is the `simulate` command: "on your history, this would have saved X and missed Y".

The leakage rule (a feature for job *k* uses only jobs with `seq < k`) is enforced in the thesis by `tests/test_no_leakage.py`. Online use satisfies it by construction, because the tool only ever sees past runs.

## Interfaces

```python
class Signal(Protocol):           # P, R and C each implement this; config switches them on and off
    name: str
    def score(self, ctx: Context, tests: list[TestId]) -> dict[TestId, float]: ...
    def explain(self, test: TestId) -> str: ...

class Policy(Protocol):           # order | failfast | select
    def plan(self, scores, costs, guardrails) -> Plan: ...    # Plan = order, skipped, reasons

class ReportReader(Protocol):     # RTPTorrent CSV, JUnit XML, ...
    def read(self, paths) -> list[TestResult]: ...

class RunnerAdapter(Protocol):    # generic paths, pytest, Jest, JUnit 5
    def apply(self, plan: Plan) -> None: ...
```

These are the targets; the thesis code grows into them as each module is implemented.

## Decisions

Agreed with Sashwath on 8 Dec 2026.

1. **Unit of a test:** the test file (a class in Java), not the individual test case. Every runner can reorder files, and RTPTorrent reports at class level.
2. **Store:** Parquet for the thesis; SQLite for the product store from v0.1.
3. **P model:** XGBoost in the thesis, as planned; scikit-learn `HistGradientBoostingClassifier` as the product default (already a dependency, lighter to install). E1 can compare the two.
4. **Test identity:** normalise to the repo-relative test file path, with one mapper per framework.
5. **Default mode:** `order` on first install.
6. **Name:** `tcp` is unsearchable (it collides with the network protocol). Rename before the v0.1 release, after checking PyPI, npm and GitHub. The package stays `tcp` until then.
7. **Layers:** `core` / `ingest` / `integrations`, enforced by `tests/test_layers.py`. Done on 8 Dec.
8. **R is language-neutral:** co-change and BM25 are the main relevance signals; name rules are an optional extra.
