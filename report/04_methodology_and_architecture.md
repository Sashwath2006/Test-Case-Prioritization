# Chapter 4: Methodology and System Architecture

This chapter details the software architecture, anti-leakage temporal replay contract, signal extraction modules ($P$, $R$, $C$), log-linear fusion engine, explainability layer, and evaluation/cost-accounting methodology.

---

## 4.1 Layered System Architecture

To ensure that the thesis benchmark core can directly power an open-source CI prioritization CLI without dataset-specific coupling, the codebase (`src/tcp/`) is organized into three strictly layered packages with unidirectional dependencies (`integrations -> ingest -> core`):

```text
src/tcp/
  core/            language- and dataset-neutral prioritization & evaluation core
    schema.py      common table contract (JOBS, TEST_RUNS, MIN_DURATION_S = 0.01)
    signals/       history.py (P features), change.py (R), cost.py (C)
    models/        failure_model.py (XGBoost P classifier + recency cold-start)
    fusion/        engine.py (log-linear fusion, breakdown, validation tuning)
    explain/       explain.py (per-test one-line driver explanations)
    eval/          metrics.py, harness.py, baselines.py, stats.py, budget.py
  ingest/          dataset and Git adapters (rtptorrent.py, git_diffs.py, change_context.py)
  integrations/    user-facing entry points (cli.py: `tcp rank --build <id>`)
```

`tcp.core` imports nothing from `tcp.ingest` or `tcp.integrations`, and performs no Git subprocess calls or dataset-specific parsing. An automated AST-based architecture test (`tests/test_layers.py`) enforces this invariant on every test run.

---

## 4.2 Data Contract & Leakage-Free Temporal Replay (`build_seq < b`)

### Common Schema and Build Inference
All input adapters normalize CI history into two Parquet tables validated by `core/schema.py` (`validate_pair`):
- **`jobs`**: one row per CI job (`job_id`, `build_id`, `build_seq`, `seq`, `commit_sha`, `commit_shas`, `parent_sha`, `changed_files`, `lines_added`, `lines_deleted`, `n_tests`, `has_failure`, `is_offender`, `is_pr`).
- **`test_runs`**: one row per `(job_id, test_id)` (`orig_index`, `methods_run`, `failed`, `skipped`, `duration_s`). Negative raw durations are clamped to `0` and floored at `MIN_DURATION_S = 0.01 s` so $\log C(t)$ is always finite.

In Travis CI (and RTPTorrent v1.0), multiple sibling jobs of one build run concurrently on the same commits (for example across different JDK configurations). `ingest/rtptorrent.py` groups consecutive jobs within `MAX_SIBLING_GAP = 10` job IDs that built identical commit sets into inferred builds (`build_id`, ordered monotonically by `build_seq`). Gate 1 verified against the archive's ground-truth failing-job build IDs that **zero Travis builds are split** by this inference (`results/phase1_join_report.md`).

### Temporal Split & Replay Isolation
`core/eval/harness.py` partitions builds in strict chronological `build_seq` order—never shuffling—into **60% training, 10% validation, and 30% testing** (`assign_splits`). Because failures cluster early in project histories, cuts are counted in eligible failing jobs (`has_failure == True` and `n_tests >= 6`, `split_by="eligible"`) while always placing boundaries strictly between whole builds.

During `replay()`, a ranker's `order(job, tests)` method receives only `PRE_RUN_JOB_COLUMNS` and `PRE_RUN_TEST_COLUMNS` (`test_id`, `orig_index`)—verdicts, current durations, and `is_offender` are hidden. The harness invokes `observe(build_jobs, build_runs)` **only after every job in build $b$ has been scored**, guaranteeing by construction that no job can learn from its own outcome, a sibling job in the same build, or any future build (`build_seq >= b`). Automated invariance tests (`tests/test_no_leakage.py`) verify across `history_features`, `cost_features`, and `change_features` that mutating or truncating builds $\ge b$ produces bit-identical features for build $b$, while sibling jobs within the same build remain invisible to one another.

---

## 4.3 Failure Probability Signal ($P$)

Implemented in `core/signals/history.py` (`TestHistory`) and `core/models/failure_model.py` (`FailureModel`):

1. **15 Historical Features (`HISTORY_FEATURES`):** For each candidate test class, `TestHistory` tracks running state across `build_seq < b`: total prior `runs`, prior `fails`, `fail_rate`, `is_new`, `last_failed`, consecutive `fail_streak`, `runs_since_fail`, `builds_since_fail`, `builds_since_run`, `age_builds`, `fails_last_5`, `fails_last_10`, verdict `flips` (a flakiness indicator), fast EWMA (`ewma_fast`, $\alpha = 0.8$), and slow EWMA (`ewma_slow`, $\alpha = 0.2$).
2. **Cold-Start Ladder & Expanding-Window Retraining:** Before `min_failures = 10` positive failing runs have been observed, `FailureModel.predict()` falls back to `ewma_fast` (matching the `RecentlyFailed(alpha=0.8)` baseline). Thereafter, an XGBoost classifier (`n_estimators=200`, `max_depth=4`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `tree_method="hist"`, `n_jobs=1`, `random_state=0`) is refit every `retrain_every = 50` jobs on all accumulated prior `(feature, verdict)` pairs with dynamic class balancing (`scale_pos_weight = negatives / positives`).
3. **Uncalibrated Risk Score:** `scale_pos_weight` re-weights the rare failing class (failing runs are `0.2–1.4%` of runs on the results projects), which shifts `predict_proba` upward relative to the true per-run failure rate, and before the first fit $P$ is the `ewma_fast` recency score rather than a model output. $P$ is therefore an uncalibrated risk score: it orders tests and enters the fusion as $\log P$, but its values are not failure probabilities. The "fail risk" percentage printed by `tcp rank` (§4.6) is this score.

---

## 4.4 Language-Neutral Change Relevance Signal ($R$)

Implemented in `core/signals/change.py` (`TestChange`) backed by point-in-time Git extraction in `ingest/change_context.py`:

- **Language-Neutral Tokenization:** `tokenize()` splits identifiers across CamelCase boundaries, `snake_case`, slashes, dots, and punctuation, lowercases tokens, and drops single-character noise. `tokenize_path()` further filters generic path segments (`src`, `main`, `test`, `tests`, `java`, `py`, `js`, `ts`).
- **Four Core Components in $[0, 1]$:**
  1. **Co-Change (`co_change`):** `TestChange` maintains an incremental inverted index `_file_commits[path] -> set[commit_id]` updated inside `observe()` once per unique `commit_sha` (skipping bulk commits with $> 100$ changed files and never double-counting sibling jobs on the same commit). For a job's `changed_files` $F$ and test path $t_{\text{path}}$, direct edits to the test file receive $1.0$; otherwise, using zero-prior shrinkage ($k = 2.0$):
     $$\text{co\_change}(F, t) = \max_{f \in F} \frac{c(f, t_{\text{path}})}{c(f) + k}, \quad \text{with } 0.0 \text{ when } c(f, t_{\text{path}}) = 0.$$
  2. **Point-in-Time BM25 (`bm25_sim`):** `ingest/change_context.py` extracts commit diff lines via `git diff -U0 -M <first-parent|EMPTY_TREE> <commit_sha>` and resolves each `test_id` to its exact `(test_path, blob_sha)` in `git ls-tree -r -z <commit_sha>`—never reading `HEAD` or future commits. Because test source files rarely change on every commit, blobs are read and tokenized once per unique `blob_sha` via a single `git cat-file --batch` pass and cached in `data/interim/`. Commits missing from the archived repository (e.g., deleted pull-request commits; `0.3%` of `okhttp` commits) receive empty test paths (`0.32%` of `okhttp` commit–test rows have no resolved test file): `bm25_sim` is `0` for every test of such a job, and `co_change` falls back to the dotted test ID, which never matches a repository path, so it is `0` as well; only `co_failure` and `path_sim` remain active. The BM25 query holds the names of every changed file plus the changed lines of the push's head commit diffed against its first parent. Single-commit pushes are covered fully; for multi-commit pushes (`21.0%` of `titan` jobs, `2.1%` of `okhttp` jobs), `changed_files` spans all built commits while the diff lines come from the head commit only. Okapi BM25 ($k_1 = 1.5, b = 0.75$) scores test tokens against diff tokens, normalized to $[0, 1]$ per job by the maximum job score with an explicit zero-overlap guard returning `0.0`.
  3. **Co-Failure (`co_failure`):** Updated strictly inside `observe()` after build $b$ completes, tracking $\text{runs}(f, t)$ and $\text{fails}(f, t)$ when file $f$ was modified:
     $$\text{co\_failure}(F, t) = \max_{f \in F} \frac{\text{fails}(f, t)}{\text{runs}(f, t) + k}, \quad k = 2.0, \quad 0.0 \text{ when } \text{fails}(f, t) = 0.$$
  4. **Path Similarity (`path_sim`):** Maximum token Jaccard overlap between `tokenize_path(f)` for $f \in F$ and `tokenize_path(t_path)`, providing a zero-history day-0 relevance signal.
- **Aggregation & Optional Naming Heuristic:** `TestChange.score()` returns the arithmetic mean of active components. Language-specific regex matching (`configs/naming/java.yaml`, `name_match`) is gated behind `use_naming_rules=False` (off by default) and evaluated separately in the E2 ablation.

---

## 4.5 Execution Cost Signal ($C$)

Implemented in `core/signals/cost.py` (`TestCost`):

- **Online Running Statistics (`COST_FEATURES`):** Maintains per-test running `mean_duration_s` and sample `duration_var_s` ($0.0$ after 1 run, `ddof=1` for $\ge 2$ runs) in $O(1)$ space via Welford's online algorithm, plus `median_last_5_s` over a 5-run sliding `deque`.
- **Corrupt-Row Protection & Cold-Start Fallback:** Inside `observe()`, non-finite durations (`NaN`, `inf`) are skipped before updating Welford's accumulators, and finite values $< 0.01\text{ s}$ are floored at `MIN_DURATION_S = 0.01 s`. `estimate(..., stat="median_last_5")` defaults to `median_last_5_s` (resisting transient CI runner outliers while adapting to test runtime drift); unseen tests receive the median estimate of known tests in the current job (or `DEFAULT_COLD_START_S = 1.0 s` if no test in the job has history).

---

## 4.6 Log-Linear Fusion Engine, Tuning, and Explainability

Implemented in `core/fusion/engine.py` (`FusionRanker`, `fuse_scores`) and `core/explain/explain.py`:

$$\text{score}(t) = \alpha \log P_{\text{safe}}(t) + \beta \log\bigl(\varepsilon + R_{\text{safe}}(t)\bigr) - \gamma \log C_{\text{safe}}(t)$$

1. **Numerical Safety & Deterministic Ordering:** Non-finite inputs are explicitly replaced before clipping (`np.where(np.isfinite(x), x, fallback)`), with $P_{\text{safe}} \in [10^{-6}, 1.0]$, $R_{\text{safe}} \in [0.0, 1.0]$, and $C_{\text{safe}} \ge 0.01\text{ s}$. Ties in $\text{score}(t)$ are broken deterministically in original CI order (`orig_index`) via `np.lexsort`.
2. **Modular Ablation Arms:** All E2 configurations execute through the exact same `FusionRanker` by setting disabled weights to `0.0`: `p_only` $(\alpha=1, \beta=0, \gamma=0)$, `p_r` $(\gamma=0)$, `p_c` $(\beta=0)$, and `p_r_c` $(\alpha, \beta, \gamma > 0)$.
3. **Validation-Only Weight Tuning:** Because signal states depend only on ground-truth prior build outcomes, `collect_validation_signals()` replays `train + validation` once to cache validation `(P, R, C)` vectors without touching the test split. `tune_fusion_weights()` fixes $\alpha = 1.0$ (scale invariance) and grid-searches $\beta, \gamma \in \{0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0\}$ and $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ maximizing mean validation `APFDc` (with `APFD` tie-breaker). Remaining ties are resolved toward the smallest $\beta$, $\gamma$, and $\varepsilon$, and because the grid contains no `0`, a tuned arm cannot switch a signal off entirely.
4. **Explainability & CLI:** `FusionBreakdown` retains `(score, p_term, r_term, c_term, p, r, c)`. `explain_job()` combines these with `TestChange.features()` and `is_new` to render one-line driver explanations (e.g., `"6.9% fail risk, test file changed, 0.04 s"`, where "fail risk" is the uncalibrated $P$ score of §4.3 printed as a percentage), exposed via `tcp rank --build <id>` (`--project`, `--job`, `--top`, `--json`).

---

## 4.7 Evaluation Metrics, Statistics, and Fail-Fast Cost Model

- **Prioritization Metrics (`core/eval/metrics.py`):** For a failing job with $n$ tests, $m$ failing tests at 1-based positions $TF_i$, and durations $t_j$:
  $$\text{APFD} = 1 - \frac{\sum_{i=1}^{m} TF_i}{nm} + \frac{1}{2n}, \qquad \text{APFDc} = \frac{\sum_{i=1}^{m}\left(\sum_{j=TF_i}^{n} t_j - \frac{1}{2}t_{TF_i}\right)}{m \sum_{j=1}^{n} t_j}$$
  alongside Time to First Failure ($\text{TTFF}$, seconds until the first failing test finishes) and `budget_recall` at `10%`, `25%`, and `50%` (and 15 points from `5%` to `100%` in E4) of total suite duration.
- **Statistical Testing (`core/eval/stats.py`):** Paired two-sided Wilcoxon signed-rank tests across identical jobs (reporting wins, losses, and $p$-values) paired with Vargha–Delaney $A_{12}$ effect sizes (`negligible`, `small`, `medium`, `large`).
- **Fail-Fast Cost & Carbon Accounting (`core/eval/budget.py`, `configs/cost.yaml`):** Gross runner-time saved against the original CI order is $\sum (\text{TTFF}_{\text{original}} - \text{TTFF}_{\text{ranker}})$ across failing test-split jobs (and analogously against `recently_failed`). Net savings subtract ranker inference latency (`mean_latency_ms` from E2) and amortized XGBoost retraining time ($\text{fit\_time} / 50$) charged across **all** test-split jobs (both passing and failing). Runner-minutes are converted to USD and $\text{kg CO}_2\text{e}$ under three documented scenarios: **Low** (`$0.008/min`, `20 W`, `150 gCO2e/kWh`), **Mid** (`$0.016/min`, `45 W`, `380 gCO2e/kWh`), and **High** (`$0.032/min`, `90 W`, `480 gCO2e/kWh`).
