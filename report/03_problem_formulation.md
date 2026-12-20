# Chapter 3: Problem Formulation and Experimental Design

This chapter states the prioritization problem formally (§3.1–§3.2), defines the effectiveness metrics (§3.3) and the statistical procedures (§3.4), describes the dataset, the project selection and the temporal splits (§3.5), and sets out the experiments that answer RQ1–RQ5 (§3.6). Chapter 4 describes how the signals and the replay harness implement this formulation.

---

## 3.1 CI History Model and Notation

A project's CI history is a sequence of **builds**. A push triggers one build, which consists of one or more **jobs** that run at the same time on the same commits, for example one job per JDK version. Builds are numbered in time order by `build_seq`, and jobs carry a global order `seq`. RTPTorrent has no timestamps, so both orders are derived from job identifiers (§3.5.1).

For a job $j$ in build $b = b(j)$:

- $T_j = \{\tau_1, \dots, \tau_n\}$ is the set of $n = |T_j|$ test classes that ran in the job;
- $x_j$ is the job's pre-run information: its commits, changed files and diff, line counts, pull-request flag, and the identifiers and original CI positions of its test classes;
- after the job has run, each test class $\tau \in T_j$ has a verdict $f_j(\tau) \in \{0, 1\}$, where $1$ means at least one failure or error, and a duration $d_j(\tau) \ge 0.01\text{ s}$;
- the job is a **failing job** if $\sum_{\tau \in T_j} f_j(\tau) \ge 1$.

The history visible when build $b$ starts holds the pre-run information and outcomes of every job in a strictly earlier build:

$$\mathcal{H}_{<b} = \Bigl\{\bigl(x_k,\ \{(f_k(\tau), d_k(\tau))\}_{\tau \in T_k}\bigr) \;:\; b(k) < b \Bigr\}.$$

Jobs of build $b$ itself are excluded, including the sibling jobs of $j$, because they run at the same time as $j$; a real CI system would not have their outcomes when $j$ starts.

---

## 3.2 The Test Ordering Problem

### 3.2.1 Rankers and the Objective

A **ranker** $\rho$ maps a job's pre-run information and the visible history to an execution order of its tests:

$$\pi_j = \rho\bigl(x_j, T_j, \mathcal{H}_{<b(j)}\bigr),$$

where $\pi_j(k)$ is the test class executed at position $k$. The ranker never sees $f_j$ or $d_j$ for the job it orders. Given a quality measure $Q(\pi_j; f_j, d_j)$ computed after the run (§3.3), the goal is a ranker that maximizes mean quality over the failing jobs of the test window, $J^{\text{fail}}_{\text{test}}$:

$$\rho^{*} = \arg\max_{\rho}\ \frac{1}{\lvert J^{\text{fail}}_{\text{test}} \rvert} \sum_{j \in J^{\text{fail}}_{\text{test}}} Q\Bigl(\rho\bigl(x_j, T_j, \mathcal{H}_{<b(j)}\bigr);\ f_j, d_j\Bigr).$$

For TTFF, where lower is better, the objective is a minimization. Only failing jobs enter the objective because the metrics are undefined when nothing fails, and under fail-fast execution the order of a passing job does not change its running time.

### 3.2.2 The Anti-Leakage Condition

The restriction of $\rho$ to $\mathcal{H}_{<b(j)}$ is the anti-leakage condition. For every feature $\phi$ a ranker computes for test $\tau$ of job $j$, any two histories that agree on all builds before $b(j)$ must produce the same value:

$$\mathcal{H}_{<b(j)} = \mathcal{H}'_{<b(j)} \;\Longrightarrow\; \phi\bigl(x_j, \tau, \mathcal{H}\bigr) = \phi\bigl(x_j, \tau, \mathcal{H}'\bigr).$$

The harness enforces this by construction: a ranker receives only pre-run columns, and it observes the outcomes of build $b$ only after every job of build $b$ has been scored (§4.2). `tests/test_no_leakage.py` checks the property on the implementation by modifying or deleting builds $\ge b$ and asserting that the history, cost and change features of build $b$ stay identical, and that sibling jobs remain invisible to one another.

### 3.2.3 The Ranker Family

All rankers in this thesis are score-based: they sort a job's tests by decreasing score and break ties by original CI position (`orig_index`). The proposed ranker scores each test with the log-linear fusion of §4.6,

$$s(\tau) = \alpha \log P(\tau) + \beta \log\bigl(\varepsilon + R(\tau)\bigr) - \gamma \log C(\tau),$$

where $P$, $R$ and $C$ are computed from $(x_j, \tau, \mathcal{H}_{<b(j)})$ only. Setting $\beta = 0$, $\gamma = 0$, or both, gives the ablation arms `p_c`, `p_r` and `p_only`.

The log-linear form has a simple reading. Since $s(\tau) = \log\bigl(P^{\alpha}(\varepsilon + R)^{\beta} / C^{\gamma}\bigr)$, sorting by $s$ is sorting by failure risk times relevance per unit of cost. With $\alpha = \gamma = 1$ and $\beta = 0$ it sorts by $P/C$, the ratio rule that an exchange argument justifies for sequential testing. Peng et al. [11] use the same product form with every exponent equal to one in their CCHIR technique, which orders tests by failure frequency × IR score ÷ prior execution time. If test failures were independent events with probabilities $p_i$ and the job stopped at the first failure, the expected test time of an order $\pi$ would be

$$\mathbb{E}[\text{time}] = \sum_{k=1}^{n} c_{\pi(k)} \prod_{i<k} \bigl(1 - p_{\pi(i)}\bigr).$$

Swapping two adjacent tests $u$ and $v$ changes only their two terms, which share the same prefix product: running $u$ first costs $c_u + (1-p_u)c_v$ and running $v$ first costs $c_v + (1-p_v)c_u$. Running $u$ first is cheaper exactly when $p_u/c_u > p_v/c_v$, so the expected time is minimized by sorting on $p/c$. The thesis does not rely on this idealization, because $P$ is an uncalibrated risk score and failures within a job are correlated. Instead it tunes $\beta$, $\gamma$ and $\varepsilon$ on the validation window, with $\alpha = 1$ fixed because the order is invariant to a positive rescaling of all three weights.

---

## 3.3 Effectiveness Metrics

For a failing job executed in order $\pi$, let $n$ be the number of test classes, $m \ge 1$ the number of failing test classes, $TF_i$ the 1-based position of the $i$-th failing test class in the order, $t_k$ the duration of the test class at position $k$, and $D = \sum_{k=1}^{n} t_k$ the total suite time. All four metrics are implemented in `core/eval/metrics.py`.

**APFD** [5], [17] measures how early failures appear by position:

$$\text{APFD} = 1 - \frac{\sum_{i=1}^{m} TF_i}{n\,m} + \frac{1}{2n}.$$

Since a uniformly random order places each failing test at expected position $(n+1)/2$, its expected APFD is exactly $0.5$; the `random` baseline scores `49.07–52.00%` on the three main projects (§5.2).

**APFDc** [12] is the cost-cognizant version. With unit fault severities, as here, it is

$$\text{APFDc} = \frac{\sum_{i=1}^{m}\Bigl(\sum_{k=TF_i}^{n} t_k - \tfrac{1}{2}\, t_{TF_i}\Bigr)}{m\,D}.$$

For each failing test, the numerator is the suite time still remaining when that test runs, counting half of its own duration. APFDc therefore measures how early failures appear in time. When all durations are equal it reduces exactly to APFD.

**Time to First Failure (TTFF)** is the number of seconds until the first failing test class finishes:

$$\text{TTFF} = \sum_{k=1}^{TF_1} t_k.$$

Under fail-fast CI it equals the job's test time, which is why E7 builds its cost model on it.

**Budget recall** at $k\%$ is the share of failing test classes that finish within $k\%$ of the total suite time:

$$R@k\% = \frac{1}{m}\,\Bigl\lvert \Bigl\{\, i \;:\; \textstyle\sum_{l=1}^{TF_i} t_l \le \tfrac{k}{100}\, D \Bigr\} \Bigr\rvert.$$

The thesis reports $k \in \{10, 25, 50\}$ in E2 and 15 budgets from 5% to 100% in E4.

The **`optimal`** order runs failing tests first, shortest first, and then the remaining tests in their original order. No order scores higher on any of the four metrics, but it needs the verdicts, so it serves only as a ceiling, never as a ranker.

### Worked Example: Position versus Time

Consider a job with four test classes: a slow passing test $S$ (40 s), a failing test $F$ (2 s) and two fast passing tests $x$ and $y$ (1 s each), so $D = 44$ s. Table 3.1 compares two orders. The values were computed with `core/eval/metrics.py`.

*Table 3.1: Two orders of the same four-test job.*

| Order | APFD | APFDc | TTFF (s) | R@10% | R@25% | R@50% |
|---|---:|---:|---:|---:|---:|---:|
| $\pi_1 = [S, F, x, y]$ | **0.625** | 0.068 | 42.0 | 0 | 0 | 0 |
| $\pi_2 = [x, y, F, S]$ | 0.375 | **0.932** | **4.0** | **1** | **1** | **1** |

APFD prefers $\pi_1$ because $F$ sits at position 2 rather than 3. The time-based metrics prefer $\pi_2$ because $F$ finishes after 4 s instead of 42 s. Adding the cost signal $C$ makes exactly this trade (§5.3, §6.2), which is why the thesis reports both families of metrics and tunes the fusion weights on APFDc.

---

## 3.4 Statistical Analysis

Every ranker orders the same test-window jobs, so each comparison of a ranker $A$ with a baseline $B$ on one metric produces paired values $(a_j, b_j)$, one pair per failing job. All tests use a significance level of $0.05$ and are implemented in `core/eval/stats.py`, with the Holm correction in `scripts/report_tables.py`.

### 3.4.1 Wilcoxon Signed-Rank Test

For each job let $\delta_j = a_j - b_j$. Jobs with $\lvert \delta_j \rvert \le 10^{-12}$, where both rankers score the same, are dropped. The remaining $n'$ differences are ranked by absolute value, with tied values receiving their average rank, and the statistic is

$$W^{+} = \sum_{j \,:\, \delta_j > 0} \operatorname{rank}\bigl(\lvert \delta_j \rvert\bigr).$$

The two-sided $p$-value for the null hypothesis that the differences are symmetric around zero comes from `scipy.stats.wilcoxon` [31]. The test needs no normality assumption, which matters because APFD-family scores are bounded and skewed.

The results tables also report wins and losses, the counts of jobs with $\delta_j > 0$ and $\delta_j < 0$. For APFD, APFDc and budget recall a positive difference favours $A$. For TTFF, where lower is better, a positive difference means $A$ is slower, so the stored "wins" count for TTFF is the number of jobs on which $A$ is slower, and the report states the direction in words (for example, "shorter TTFF on 36 jobs, longer on 32").

### 3.4.2 Holm–Bonferroni Correction

Running many tests inflates the chance of at least one false positive. The headline comparisons are therefore corrected with Holm's step-down procedure [32]. Given $N$ raw $p$-values sorted as $p_{(1)} \le \dots \le p_{(N)}$, the adjusted values are

$$p^{\text{adj}}_{(i)} = \min\Bigl\{1,\ \max_{k \le i}\ (N - k + 1)\, p_{(k)}\Bigr\},$$

and hypothesis $(i)$ is rejected when $p^{\text{adj}}_{(i)} \le 0.05$. This controls the family-wise error rate at $0.05$ under any dependence between the tests, and it rejects every hypothesis the plain Bonferroni correction rejects, sometimes more.

The **headline family** contains every comparison of the three fusion arms (`p_r`, `p_c`, `p_r_c`) against the two references (`p_only`, `recently_failed`) on three metrics (APFD, APFDc, TTFF) for the three main projects, on all failing jobs:

$$N = 3 \times 2 \times 3 \times 3 = 54.$$

Results outside this family are exploratory and reported with raw $p$-values only. These include the `HikariCP` development project, the offender subset, the $R$-component and naming arms, and budget recall. The family was fixed while the report was being written, after the experiments had run. It contains every headline comparison rather than a chosen subset, which leaves no room to pick a favourable family.

### 3.4.3 Vargha–Delaney $A_{12}$

The effect size is the Vargha–Delaney statistic [29], [30], computed over all pairs of jobs:

$$A_{12} = \frac{\#\{(k, l) : a_k > b_l\} + \tfrac{1}{2}\,\#\{(k, l) : a_k = b_l\}}{n_a\, n_b}.$$

$A_{12} = 0.5$ means no difference. Following Vargha and Delaney, $\lvert A_{12} - 0.5 \rvert < 0.06$ is negligible, $< 0.14$ small, $< 0.21$ medium, and larger values are large (equivalently, $A_{12} \ge 0.56$, $0.64$ and $0.71$ for small, medium and large effects above $0.5$). As with wins, $A_{12} > 0.5$ on TTFF means $A$ tends to be slower. This statistic compares the two pooled score distributions and ignores the pairing of jobs (§6.3); the paired inference rests on the Wilcoxon test.

---

## 3.5 Dataset, Project Selection, and Temporal Splits

### 3.5.1 RTPTorrent v1.0

The evaluation uses RTPTorrent [18] version 1.0, the release cited by its MSR 2020 paper (Zenodo record 3712290 [27]). It holds Travis CI histories of 20 open-source Java projects: for every job, the test classes that ran, their verdicts and durations, and the commits built, together with each project's Git repository. This thesis uses each project's test-result CSV, its changed-file patches (`-patches.csv`), its offender and pull-request lists, the published `baseline/` orders, the shared job-to-commit mapping (`tr_all_built_commits.csv`), and the bare Git repositories, which supply diffs and test source text.

The RTPTorrent adapter (`ingest/rtptorrent.py`) normalizes these files into the two tables of the common schema (`core/schema.py`): `jobs` and `test_runs`. The main decisions are:

- **Unit.** A test is a test class, because RTPTorrent does not log test methods. A class is failed when `failures + errors > 0` and skipped when `skipped >= count`. Negative durations are clamped to 0, and all durations are floored at 0.01 s so that $\log C$ is finite.
- **Commits.** A job can build several commits, so its changed files are the union of their files, and its `commit_sha` is the newest of them according to Git. Jobs without any commit mapping are dropped: 43.7% of `okhttp`'s raw jobs and a few percent elsewhere.
- **Order and builds.** RTPTorrent carries no timestamps (they are available only by joining TravisTorrent [18], which this thesis does not do), so `seq` is the rank of `job_id`. Jobs at most 10 identifiers apart that built exactly the same commits form one inferred build, and `build_seq` is the rank of the build. Checked against the Travis build identifiers available for failing jobs, the inference never splits a Travis build, which is the property that matters for leakage. It merges a few, such as a push build and a pull-request build of the same commits started moments apart, which only hides a little history.
- **Flags.** `is_offender` marks a job that broke a run of green builds (a new regression), and `is_pr` marks a pull-request job.

For the four projects used, the evaluated jobs were built from commits dated June 2012 to August 2016.

### 3.5.2 Gate 1 Project Selection

Candidate projects had to pass eight data-quality checks before any modelling began (`scripts/join_report.py` → `results/phase1_join_report.md`). Each check protects a later step, as Table 3.2 shows.

*Table 3.2: Gate 1 criteria and what each protects.*

| Criterion | Bar | Why it is needed |
|---|---:|---|
| Commits found in the Git repository | ≥ 95% | $R$ needs each job's diff and the test sources at that commit |
| Jobs with changed files | ≥ 70% | $R$ is uninformative for a job with no changed files |
| Failing jobs | ≥ 100 | Enough failures to train $P$, tune on validation, and test with statistical power (Yaraghi et al. [26] required at least 50 failed builds) |
| Median distinct test classes per job | ≥ 20 | Ordering matters only when there are enough tests to order |
| Raw durations > 0 s | ≥ 80% | $C$, APFDc and TTFF need real durations |
| Duration spread ($p_{90}/p_{10}$) | > 5 | The cost signal needs differences in cost to exploit |
| Sampled jobs in commit-date order | ≥ 90% | Validates `seq` as a proxy for time (50 jobs sampled with seed 0) |
| Travis builds split by the build inference | 0 | A split build would let a job learn from a concurrent sibling |

Three projects pass every check and form the benchmark. `HikariCP` passes seven but has a median of only 14 distinct test classes per job, so it is used as the development project: code was written and debugged on it, and its results are reported but kept outside the Holm family. Earlier candidates were dropped: `DSpace` fails Gate 1 for too few failing jobs, while `sling`'s repository is no longer available and `jcabi-github` is missing many cycles, commits or files, the reasons Chojnacki and Madeyski give for excluding them [14]. Chojnacki and Madeyski independently report 941 CI cycles for `titan` and 1,577 for `HikariCP`, with a mean of 14.1 test cases per cycle on `HikariCP` (the median here is 14) [14], which agrees with the job counts here. Table 3.3 summarises the four projects; the Gate 1 table in §5.1 gives every value.

*Table 3.3: Projects used in the evaluation (`results/phase1_join_report.md`).*

| | `okhttp` | `cloudify` | `titan` | `HikariCP` (dev) |
|---|---:|---:|---:|---:|
| Domain | HTTP client library | Cloud deployment platform | Graph database | JDBC connection pool |
| Jobs kept (share of raw) | 5,497 (56.3%) | 4,973 (95.5%) | 941 (87.5%) | 1,577 (94.9%) |
| Inferred builds (jobs per build) | 3,043 (1.8) | 4,971 (1.0) | 384 (2.5) | 1,518 (1.0) |
| Failing jobs | 779 | 496 | 254 | 125 |
| Offender jobs among failing | 386 | 373 | 100 | 52 |
| Median distinct test classes per job | 47 | 49 | 38 | 14 |
| Duration spread $p_{90}/p_{10}$ | 661.0× | 228.2× | 469.2× | 88.8× |
| Gate 1 | Pass | Pass | Pass | Fail (development only) |

### 3.5.3 Chronological 60/10/30 Splits

Each project's history is cut into training (60%), validation (10%) and test (30%) windows in `build_seq` order. The cuts fall only between builds, so sibling jobs always share a window, and nothing is shuffled. The windows are measured in **eligible jobs**: failing jobs with at least six test classes (`has_failure` and `n_tests >= 6`), the rule Chojnacki and Madeyski adopt from Bagherzadeh et al. [14], [28]. Formally, let $w_b$ be the number of eligible jobs in build $b$ and $W(b) = \sum_{b' \le b} w_{b'}$. The training window ends with the build at which $W$ first reaches $\operatorname{round}(0.6\, W_{\text{total}})$, and the validation window ends where $W$ first reaches $\operatorname{round}(0.7\, W_{\text{total}})$ (`assign_splits` in `core/eval/harness.py`).

Counting eligible jobs instead of builds was a deliberate choice. Failures cluster early in each project's history, so a 60/10/30 cut by builds left only 69 (`okhttp`), 31 (`cloudify`) and 36 (`titan`) eligible jobs in the test window. Counting eligible jobs gives 215, 149 and 76 (Table 3.4). The cost is that the cut positions use failure counts from the whole history. No feature or ranker sees these labels, but the placement of the test window is informed by where failures occur; §6.3 lists this as a threat to internal validity.

*Table 3.4: Window sizes as eligible failing jobs / all jobs.*

| Project | Training | Validation | Test | Test offenders | Test failing share |
|---|---:|---:|---:|---:|---:|
| `okhttp` | 430 / 2,137 | 72 / 290 | 215 / 3,070 | 68 | 7.00% |
| `cloudify` | 298 / 2,253 | 49 / 196 | 149 / 2,524 | 101 | 5.90% |
| `titan` | 154 / 487 | 24 / 42 | 76 / 412 | 22 | 18.45% |
| `HikariCP` (dev) | 64 / 1,066 | 11 / 37 | 32 / 474 | 13 | 6.75% |

Because failures cluster early, the test window covers the later and longer part of each history in jobs; for `okhttp` it holds 3,070 of the 5,497 jobs. The three main projects' test windows hold `6,006` jobs, of which `440` are eligible failing jobs. These are the populations used by E7.

The windows play different roles. Every ranker replays the whole history in `build_seq` order and observes each build after scoring it, so by the time it reaches the test window it has learned from the training window, the validation window and the earlier test builds, as a deployed CI tool would. Only validation jobs are used to choose the fusion weights, and test jobs are scored once per experiment.

---

## 3.6 Experimental Design

### 3.6.1 Research Questions and Experiments

Each research question from §1.3 is answered by one experiment. Every experiment reads a configuration from `configs/experiments/` and writes CSVs to `results/`, and every number in Chapter 5 is taken from those CSVs.

*Table 3.5: Experiments.*

| RQ | Experiment | Rankers compared | Measures | Output |
|---|---|---|---|---|
| RQ1 | E1: baselines | `original`, `random` (mean of 10 seeds), `shortest_first`, `recently_failed` ($\alpha = 0.8$), RTPTorrent's published `matrix-naive` and `matrix-conditional-prob`, `p_only`; `optimal` as ceiling | APFD, APFDc, TTFF, $R@\{10, 25, 50\}\%$; Wilcoxon, $A_{12}$ | `results/e1_baselines.csv` |
| RQ2 | E2: signal ablation | `p_only`, `p_r`, `p_c`, `p_r_c` against `p_only` and `recently_failed`; $R$ components (`p_r_co_change`, `p_r_bm25`, `p_r_co_failure`, `p_r_path`); `p_r_naming` | As E1, plus scoring latency; Holm over the 54-test family | `results/e2_ablation.csv`, `e2_ablation_stats.csv`, `e2_tuned_weights.csv`, `e2_holm_and_naming.csv` |
| RQ3 | E4: budget curves | E2 arms and baselines | $R@k\%$ at 15 budgets from 5% to 100%; area under the curve | `results/e4_budget.csv` |
| RQ4 | E6: cross-project | E1 baselines and the four E2 arms | Per-project and macro-average metrics; average ranks | `results/e6_projects.csv`, `e6_macro_summary.csv` |
| RQ5 | E7: cost report | `recently_failed`, `p_only`, `p_r`, `p_c`, `p_r_c`, `optimal` | Gross and net runner-minutes, USD, kg CO₂e, break-even failure rate | `results/e7_cost.csv` |

E1 and E2 report every metric both on all failing jobs and on the offender subset, the jobs that broke a run of green builds. The offender subset asks whether a ranker finds new regressions and not only tests that keep failing. The numbering has gaps because two planned experiments were cut from the scope: E3, a learned ranker compared with the formula, and E5, a cold-start study.

### 3.6.2 Tuning and Evaluation Protocol

1. **Fixed settings.** The model and signal settings are fixed in the experiment configurations and are not tuned on the test window. They are the XGBoost hyperparameters and retraining every 50 jobs, the cold-start threshold of 10 failing runs, the recency $\alpha = 0.8$, BM25 $k_1 = 1.5$ and $b = 0.75$, the shrinkage constant $k = 2.0$ for co-change and co-failure, and the 5-run median for cost (Chapter 4).
2. **Validation-only weight tuning.** For each project and arm, the harness replays the training and validation windows once and caches the validation $(P, R, C)$ vectors. It then fixes $\alpha = 1$ and grid-searches the weights each arm uses, with $\beta, \gamma \in \{0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 4\}$ and $\varepsilon \in \{10^{-4}, 10^{-3}, 10^{-2}\}$, maximizing mean validation APFDc: $\beta$ and $\varepsilon$ for `p_r` and each $R$-component arm, $\gamma$ for `p_c` (with $\varepsilon$ fixed at $10^{-3}$, where it has no effect), and all three for `p_r_c`. Ties are broken by APFD and then toward the smallest $\beta$, $\gamma$ and $\varepsilon$. The grid contains no zero, so a tuned arm cannot switch a signal off; §6.2 discusses the consequences.
3. **Single test pass.** With the tuned weights, each arm replays the full history and scores the eligible jobs of the test window once per experiment.
4. **Determinism.** XGBoost runs with `n_jobs=1` and `random_state=0`, `random` is averaged over 10 seeds, and all committed results come from one macOS (arm64) machine. At Gate 2 the XGBoost seed alone moved `p_only`'s mean APFD by about $\pm 0.7$ points, so differences of that size between model-based arms are not interpreted without the statistical tests.

### 3.6.3 Fail-Fast Cost Model (E7)

E7 asks what better ordering saves when CI stops each job at its first failing test class. Under that policy a failing job's test time is its TTFF, and a passing job runs its whole suite whatever the order, so savings come only from failing jobs while overhead is paid on every job. For a ranker $\rho$, with $F$ the eligible failing jobs and $A$ all jobs of the test window:

$$G_\rho = \sum_{j \in F} \bigl(\text{TTFF}^{\text{orig}}_j - \text{TTFF}^{\rho}_j\bigr), \qquad O_\rho = \lvert A \rvert \Bigl(\bar{\ell}_\rho + \frac{f_\rho}{50}\Bigr), \qquad N_\rho = G_\rho - O_\rho,$$

where $G_\rho$ is the gross saving against the original CI order, $\bar{\ell}_\rho$ is the ranker's mean scoring latency per job (measured in E2), $f_\rho$ is the measured time of one XGBoost refit, amortized over the 50 jobs between refits, and $N_\rho$ is the net saving. The gross saving against `recently_failed` is computed the same way.

Each net saving in seconds is converted under three scenarios $s \in \{\text{low}, \text{mid}, \text{high}\}$ (`configs/cost.yaml`). The power figure $W_s$ already includes data-centre PUE, following the structure of Lannelongue et al. [33]:

$$\text{USD}_s = \frac{N_\rho}{60}\, u_s, \qquad E_s\,[\text{kWh}] = \frac{N_\rho}{3600} \cdot \frac{W_s}{1000}, \qquad \text{CO}_2\text{e}_s\,[\text{kg}] = E_s \cdot \frac{g_s}{1000}.$$

*Table 3.6: Cost scenarios (`configs/cost.yaml`).*

| Scenario | Runner price $u_s$ (USD/min) | Effective power $W_s$ incl. PUE (W) | Grid intensity $g_s$ (gCO₂e/kWh) |
|---|---:|---:|---:|
| Low | 0.008 | 20 | 150 |
| Mid | 0.016 | 45 | 380 |
| High | 0.032 | 90 | 480 |

The **break-even failure rate** is the share of failing jobs at which the per-job overhead equals the expected saving:

$$r^{*}_\rho = \frac{O_\rho / \lvert A \rvert}{G_\rho / \lvert F \rvert}.$$

A ranker pays for itself whenever the observed failing share $\lvert F \rvert / \lvert A \rvert$ exceeds $r^{*}_\rho$.

The model rests on three assumptions, each revisited in §6.3. Test classes run sequentially on one runner and the job stops at the first failure; build and compile time are excluded. Prices, power and grid intensity are modelled scenarios rather than measurements of the original Travis CI hardware. And the overhead covers scoring and XGBoost retraining but not the Git diff, tree and blob preprocessing behind $R$, so $O_\rho$ and $r^{*}_\rho$ are lower bounds.
