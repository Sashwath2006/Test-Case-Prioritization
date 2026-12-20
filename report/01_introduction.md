# Chapter 1: Introduction

This chapter explains why the order in which CI runs its tests matters, states the problem this thesis addresses and the research questions it answers, summarises the approach and the results, and lists the contributions and the organisation of the remaining chapters.

---

## 1.1 The CI Test-Suite Bottleneck

Continuous Integration (CI) builds and tests a project automatically whenever a developer pushes a change. Hilton et al. [1] analysed 34,544 open-source projects on GitHub and about 1.5 million CI builds and found CI in use in most of the popular projects, with adoption still growing. Every push therefore starts a run of the regression test suite, and on a large project that run is the slowest part of the feedback loop.

Most CI configurations run the suite in a fixed order that has nothing to do with the change being tested. If the test that catches a regression sits near the end of that order, the developer waits for almost the whole suite before learning that something broke. The three RTPTorrent projects studied in this thesis show how large the wait can be: under their original CI order, the first failing test class finishes after `826.6 s` on average across projects (macro-average Time to First Failure, TTFF), and after `2,327.1 s`, about 39 minutes, on `titan`. An oracle that knew the verdicts in advance would surface the first failure after `38.9 s` (Chapter 5).

The wait also costs money and energy. When CI runs fail-fast, stopping a job at its first failing test, every second a failing test spends waiting in the queue is a second of paid runner time. Large organisations have concluded that they cannot run every test on every change. Memon et al. [2] report that Google, despite large testing resources, cannot regression-test each code change individually, and Facebook and Microsoft run learned models that choose a subset of tests for each change [3], [4].

Test Case Prioritization (TCP) addresses the same problem without dropping any test: it reorders the suite so that the tests most likely to fail run first [5], [6]. If the whole suite still runs, nothing is skipped and no failure is missed; failures simply arrive earlier. If CI stops at the first failure, earlier failures also mean shorter jobs. This thesis studies TCP for CI and measures both effects.

---

## 1.2 Motivation

Where a test should go in the order for a particular job depends on three questions:

1. **Has this test failed often or recently?** Tests that failed in recent builds tend to fail again, and history-based heuristics exploit this [7]–[9]. In this thesis the simple `recently_failed` heuristic turned out to be the strongest baseline.
2. **Is this test related to the files the commit changed?** At Google, the tests that fail are generally "closer" to the code they test [2], and information-retrieval techniques that match a commit's diff against test source text find such tests without coverage data [10], [11].
3. **How long does this test take?** Of two tests equally likely to fail, the cheaper one gives the answer sooner. The cost-cognizant APFDc metric rewards orders that find failures early in time rather than early in position [12].

Prior techniques usually answer one or two of these questions inside a single model, which makes it hard to say how much each answer contributes. Peng et al. [11] found that combining IR features with execution time and failure history beats IR alone, but ML-based TCP has been evaluated on different datasets with different metrics and setups, which makes results hard to compare [13], [14]. Three further gaps motivate this thesis; Chapter 2 reviews them in detail:

- Many change-aware techniques depend on code coverage or language-specific analysis, which ties them to one ecosystem.
- Learning from CI history invites leakage. Jobs of the same build run at the same time, so a model that learns from a sibling job's outcome uses information a real CI system would not yet have.
- Among the studies reviewed in Chapter 2, savings are reported as metric gains, time reductions or compute savings. One study charges the prioritizer's running time where it exceeds the build time [14], and none reports its savings as emissions.

---

## 1.3 Problem Statement

For each CI job, order its test classes so that failing tests finish as early as possible, using only information available before the job runs: the job's changed files and diff, and the outcomes and durations of earlier builds (`build_seq < b`). The method must:

1. work from data every Git repository and CI log provides, without coverage instrumentation or language-specific parsing;
2. keep its signals separate, so that each can be switched off and its contribution measured; and
3. report its fail-fast CI savings net of its own overhead, in runner-minutes, money and CO₂e.

Chapter 3 states the problem formally. The thesis answers five research questions, each tied to one experiment (§3.6):

- **RQ1 (E1):** Does a learned failure model beat simple orderings, including the `recently_failed` heuristic?
- **RQ2 (E2):** What does each signal add when change relevance ($R$) and execution cost ($C$) are added to failure history ($P$), and which gains survive multiple-comparison correction?
- **RQ3 (E4):** What share of failures does each ordering catch within a fixed fraction of suite time?
- **RQ4 (E6):** Do the results hold across projects?
- **RQ5 (E7):** What fail-fast CI savings does better ordering yield in runner-minutes, money and CO₂e, net of model overhead?

---

## 1.4 Approach

The system ranks each job's test classes by three signals, each in its own module and each switchable on its own (Chapter 4):

- **Failure probability ($P$).** An XGBoost classifier [15] over 15 history features per test class: prior runs and failures, streaks, recency, verdict flips, and fast and slow exponentially weighted failure averages (EWMA). It uses expanding-window retraining: every 50 jobs it is refit on all earlier (feature, verdict) pairs. Until 10 failing runs have been observed, $P$ falls back to the fast EWMA recency score that the `recently_failed` baseline uses. Class re-weighting (`scale_pos_weight`) inflates the classifier's outputs relative to true failure rates, so $P$ is an uncalibrated risk score: it orders tests, but its values are not failure probabilities.
- **Change relevance ($R$).** A language-neutral mean of four components: incremental co-change between changed files and test files, point-in-time BM25 similarity between the commit's diff and each test's source (deduplicated by `blob_sha`), zero-prior co-failure, and path-token overlap. Java class-naming rules exist as an optional extra and are off by default.
- **Execution cost ($C$).** Each test class's recent duration, tracked with Welford online statistics and a 5-run sliding median.

The signals combine as

$$\text{score}(t) = \alpha \log P(t) + \beta \log(\varepsilon + R(t)) - \gamma \log C(t),$$

with $\alpha = 1$ fixed and $\beta$, $\gamma$ and $\varepsilon$ chosen by grid search on a 10% validation window only. A replay harness gives each ranker only the pre-run columns of a job and lets it observe a build only after every job of that build has been scored, so the ranker cannot learn from its own outcome, a sibling job or a later build. Invariance tests check this for every feature. The code is split into three layers (`integrations -> ingest -> core`), and a command-line tool, `tcp rank`, prints the ranked tests of any build with a one-line reason for each.

---

## 1.5 Summary of Results

The system was evaluated by leakage-free temporal replay on three RTPTorrent v1.0 projects (`okhttp`, `cloudify`, `titan`), with `HikariCP` as the development project (Chapter 5):

- Across the three projects, $P+R$ leads macro-average APFD (`90.04%`). Full $P+R+C$ reaches parity with `recently_failed` on macro-average APFDc (`84.22%` vs. `84.18%`) and lowers mean TTFF to `170.1 s`, against `826.6 s` for the original CI order and `243.3 s` for `recently_failed`. The TTFF lead comes mostly from `titan`, where it is not statistically significant.
- After Holm–Bonferroni correction over 54 headline comparisons, the significant gains are on `cloudify`, where adding $R$ lifts APFD (`94.47%` → `97.40%` for $P+R+C$, `+2.93 pp`, $p_{\text{adj}} = 0.002$). No fusion arm significantly outperforms `recently_failed` on any main project after correction, and adding $C$ lowers position-based APFD on `okhttp` while raising time-based APFDc there (not significantly).
- Optional Java naming rules fire on only `0.34–1.81%` of test runs on RTPTorrent (`0/164` failing runs on `titan`) and change APFD/APFDc by at most `0.23` percentage points, so the language-neutral components do not depend on them. Generalization to other languages remains untested.
- Fail-fast CI savings: across all `6,006` test-split jobs (`440` failing), $P+R+C$ nets `2,687.8` runner-minutes over the original CI order (`$21.50–$86.01`, `0.1344–1.9352 kg CO₂e`) after `1.68 min` of measured model overhead. The $P$ history backbone alone nets `99.3%` of this saving, and `titan`'s long-running suites contribute `87%`.

Failure history does most of the work. Change relevance gives a significant gain on one of the three projects, and cost trades test position for wall-clock time.

---

## 1.6 Contributions

1. **A leakage-free replay harness for CI history.** Splits and features are counted in builds: a job in build $b$ sees only builds with `build_seq < b`, never its concurrent sibling jobs. On every failing job, the harness reproduces the APFD of RTPTorrent's published original (`untreated`) and optimal orders, and invariance tests protect every feature against future data.
2. **Separable, language-neutral signals.** $P$, $R$ and $C$ live in separate modules, combine through one log-linear formula, and are tuned on validation data only. $R$ uses only version-control history and file text, so it needs neither coverage instrumentation nor a parser.
3. **A corrected ablation.** The arms $P$, $P+R$, $P+C$ and $P+R+C$, the individual $R$ components and the optional naming rules all run through the same ranker on three projects, on all failing jobs and on the subset of new regressions (offenders). Comparisons use paired Wilcoxon tests with Holm–Bonferroni correction and Vargha–Delaney effect sizes, and the negative results (the `okhttp` APFD losses, the offender subset, `titan`) are reported alongside the gains.
4. **Net fail-fast cost accounting.** Time saved is converted into runner-minutes, US dollars and kg CO₂e under three documented scenarios, net of measured scoring and retraining overhead, with break-even failure rates and an attribution of the savings to each signal.
5. **An explainable, reproducible tool.** `tcp rank` explains each ranked test in one line, every reported number is produced by a script that writes a CSV to `results/`, and the code is open source under the Apache-2.0 licence.

---

## 1.7 Scope and Assumptions

- **Granularity.** RTPTorrent records verdicts and durations per test class, so a "test" in this thesis is a test class, and the unit of ranking and evaluation is the CI job.
- **Language.** The design is language-neutral, but all four evaluated projects are Java/Maven projects built on Travis CI; behaviour on other languages is future work.
- **Ordering, not selection.** Every test still runs. Skipping low-risk tests safely is left to future work (§6.4).
- **Fail-fast assumption.** Runner-time savings exist only if CI stops at the first failing test class. Under a run-everything configuration, which is Maven Surefire's default, only feedback latency improves. The measured overhead covers model scoring and retraining but not the Git preprocessing behind $R$, so the break-even failure rates are lower bounds.

---

## 1.8 Thesis Organization

- **Chapter 2** reviews coverage-based and cost-aware TCP and their metrics (APFD, APFDc), history-based heuristics, change relevance through information retrieval and co-change, machine-learning TCP and the prior studies on RTPTorrent, and compares prior work against four design criteria.
- **Chapter 3** formalizes the ordering problem, the metrics (APFD, APFDc, TTFF, budget recall) and the statistical procedures, and describes the dataset, the Gate 1 project selection, the temporal splits and the experimental design.
- **Chapter 4** describes the architecture, the replay contract, the three signals, the fusion engine and the cost model.
- **Chapter 5** reports experiments E1, E2, E4, E6 and E7 and a case study of `tcp rank`.
- **Chapter 6** discusses the findings and trade-offs, the threats to validity, and future work.
