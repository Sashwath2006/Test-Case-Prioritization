# Chapter 2: Literature Review

This chapter reviews the work the thesis builds on. Section 2.1 places test case prioritization among the regression-testing techniques used in CI. Sections 2.2 to 2.5 cover the four lines of work the three signals draw on: coverage-based and cost-aware prioritization with its metrics, history-based heuristics, change relevance through information retrieval and co-change, and machine-learning TCP, including the studies that use RTPTorrent. Section 2.6 covers evaluation practice, and Section 2.7 compares prior work against the four design criteria of this thesis.

---

## 2.1 Regression Testing in Continuous Integration

Yoo and Harman's survey [6] divides regression-testing optimisation into three families. Test-suite minimisation removes redundant tests permanently, regression test selection runs only the tests relevant to a change, and test case prioritization orders the whole suite so that faults are revealed earlier. Minimisation and selection save time by not running some tests, which risks missing a failure. Prioritization keeps every test and only changes when each one runs.

CI changes the setting these techniques were designed for. Hilton et al. [1] found CI widely adopted by the most popular open-source projects on GitHub, so suites run on every push rather than once before a release. Elbaum, Rothermel and Penix [9] argued that techniques for CI must be inexpensive and must not rely on code coverage information. They applied test selection before code submission and prioritization after it, using failure history over recent time windows, and evaluated both on a dataset of test results from Google. Memon et al. [2] report from Google that very few tests ever fail, that the tests which do fail are generally "closer" to the code they test, and that code recently modified by more than three developers breaks more often. Liang, Elbaum and Rothermel [16] observed that prioritizing the tests inside a suite had not achieved substantial improvements in CI and prioritized whole commits instead, using test-suite failure and execution history.

At industrial scale the response has mostly been selection. Machalica et al. [3] learn a predictive test-selection model from historical test outcomes at Facebook. In production it halves the infrastructure cost of testing code changes while still reporting over 95% of individual test failures and over 99.9% of faulty changes, and it accounts for flaky tests. Mehta et al. [4] describe a language-agnostic, lightweight statistical selection model at Microsoft, evaluated on 22 repositories, which the authors report saves 15–30% of compute time while still catching about 99% of buggy pull requests. Both show that cheap signals mined from history carry much of the weight. This thesis stays with prioritization, which cannot miss a failure, and leaves safe selection to future work (§6.4).

---

## 2.2 Coverage-Based and Cost-Aware Prioritization

Rothermel et al. [5] framed TCP as scheduling test cases to improve a performance goal and focused on one such goal, the rate of fault detection. They ordered tests by their total coverage of code components, by their coverage of components not yet covered ("additional" coverage), and by their estimated ability to reveal faults, and compared these orders with untreated, random and optimal orders. To measure the rate of fault detection they used the Average Percentage of Faults Detected (APFD), the area under the curve of faults detected against the fraction of the suite executed. Elbaum, Malishevsky and Rothermel extended these comparisons into a family of empirical studies [17]. The untreated, random and optimal reference orders carry over directly to this thesis as the `original`, `random` and `optimal` baselines.

APFD treats every test as equally expensive and every fault as equally severe. Elbaum, Malishevsky and Rothermel [12] pointed out that when test costs and fault severities vary, APFD can misjudge orders, and proposed the cost-cognizant APFDc, which weights tests by their cost and faults by their severity. With equal severities and test cost measured as execution time, APFDc measures how early failures are found in time rather than in position. Chapter 3 defines both metrics. The distinction matters here because adding the cost signal $C$ raises APFDc on `okhttp` while lowering APFD (§5.3).

Coverage-based techniques have two weaknesses in CI. Coverage has to be collected with language-specific instrumentation and kept up to date as code changes, which is why Elbaum et al. [9] asked for techniques that do without it. And TCP has almost always been evaluated on seeded faults or mutants rather than real test failures [11]. Mattis et al. [18] found that many prioritization studies use few projects that rarely resemble real-world development, which motivated their RTPTorrent dataset (§2.5).

---

## 2.3 History-Based Heuristics

Kim and Porter [7] observed that the prioritization techniques of their time were memoryless: each regression-testing session was treated in isolation. They proposed using each test's execution history instead, smoothing its past observations exponentially,

$$P_k = \alpha h_k + (1 - \alpha) P_{k-1},$$

so that a larger $\alpha$ emphasises recent sessions, and evaluated the idea on the Siemens programs and the Space program under resource constraints. The `recently_failed` baseline published with RTPTorrent [18] and used in this thesis applies this rule to failures with $\alpha = 0.8$, and the fast EWMA feature of $P$ is the same quantity (§4.3).

Industrial practice took the same direction. ROCKET, by Marijan, Gotlieb and Sen [8], orders tests with a weighted function of historical failure data, test execution time and domain-specific heuristics; on industrial video-conferencing software it revealed 30% more faults within the first 20% of the suite than manual ordering did. Elbaum et al. [9] prioritize by failures within recent time windows. Chojnacki and Madeyski [14] adopt ROCKET as their primary heuristic baseline and, citing a comparison by Marijan, report that it performs comparably to or better than many ML-based methods.

These results set the bar a learned model has to clear. In this thesis, `recently_failed` is the strongest non-oracle baseline on all three projects (§5.2): the history-only XGBoost model ($P$ alone) is statistically level with it, and no fusion arm beats it significantly after correction (§5.3). History cannot say which tests relate to the change under test, though, and it says nothing about a test that has never failed. Change relevance targets these gaps.

---

## 2.4 Change Relevance: Information Retrieval and Co-Change

Change-aware prioritization asks which tests relate to the code a commit modified. Coverage answers this precisely but expensively. Information retrieval (IR) answers it from text. Saha et al. [10] reduced regression test prioritization to a standard IR problem in their tool REPiR: the differences between two program versions form the query, and the tests form the document collection. REPiR needs no dynamic profiling or static program analysis, and on eight open-source Java projects it performed better than existing dynamic and static techniques for the majority of subjects.

Peng, Shi and Zhang [11] noted that this result rested on a small dataset, seeded faults and a cost-unaware metric. They re-evaluated the approach on 2,980 failed Travis CI jobs from 123 open-source Java projects, with real test failures and both cost-aware and cost-unaware metrics. Change-aware IR scored higher than coverage-based techniques on the 565 jobs for which coverage could be collected, although a Tukey HSD test placed it in the same group as all of them, and under APFDc the cost-only order (shortest prior execution time first) was statistically indistinguishable from IR (Wilcoxon $p = 0.339$). Their hybrid techniques combine the IR score, prior execution time and historical failure frequency in every combination, and every hybrid beat the single techniques it was built from. The strongest, CCHIR, orders tests by failure frequency × IR score ÷ prior execution time. The fusion in this thesis has the same multiplicative form in log space (§3.2.3); it differs in tuning the exponents on validation data, in using a learned failure model instead of raw failure frequency, and in adding an $\varepsilon$ floor to relevance. Peng et al. also found that flaky tests had a substantial effect on the evaluation.

Mattis, Dürsch and Hirschfeld [19] studied lexical prioritization on open-source Python projects, examined trade-offs in TF-IDF-based retrieval and topic modelling, and found that even simple IR strategies detect errors almost immediately, especially when the tests were edited alongside the program code. Mattis and Hirschfeld [20] developed this into lightweight lexical test prioritization for dynamic languages. Because these methods work on identifier tokens rather than a language's syntax tree, they carry over between languages with little change.

This thesis scores diff-to-test similarity with Okapi BM25 from the probabilistic relevance framework [21]. BM25 saturates the contribution of repeated terms and normalises for document length, which suits test files of very different sizes. $R$ also draws on a second idea from mining software repositories: files that changed together in the past tend to change together again, which Zimmermann et al. [22] turned into association rules mined from version histories. The co-change and co-failure components of $R$ apply this idea to pairs of changed files and test files. Consistent with Mattis et al.'s observation about co-edited tests, a test file that the commit itself modifies receives the maximum co-change score (§4.4).

---

## 2.5 Machine-Learning TCP and Studies on RTPTorrent

### 2.5.1 Learned Prioritization in CI

Pan et al. [23] reviewed 29 primary studies of ML-based test selection and prioritization published between 2006 and 2020, classifying the techniques, the features used to train them, the metrics used to evaluate them, and how reproducible the studies are. Four strands of this work are relevant here.

- **Reinforcement learning.** Spieker et al. [24] introduced RETECS, which learns to select and prioritize tests in CI from each test's duration, last execution and failure history under the guidance of a reward function, and adapts as tests are added and removed. They evaluated it on data from three industrial case studies. Bertolino et al. [25] compared ten ML algorithms across two strategies, learning-to-rank and "ranking-to-learn" (reinforcement learning), on subjects from the Apache Commons project, and analysed how features of the code under test and of the test process influence them.
- **Supervised ranking with rich features.** Yaraghi et al. [26] defined a data model of a typical CI environment and a feature set covering all features used in earlier studies. They collected it for 25 open-source systems with enough failed builds and regression testing that takes at least five minutes, and studied the effectiveness of ML-based TCP, the impact of the features, the decay of models over time, and the trade-off between data-collection time and effectiveness. Their criticism that many earlier studies used subjects on which TCP makes little practical sense, with short test runs and few failed builds, is why Gate 1 in this thesis requires at least 100 failing jobs and a wide spread of test durations (§3.5).
- **Comparative studies.** Zhao, Hao and Zhang [13] ran 11 representative ML-based TCP techniques on 11 open-source subjects under one experimental setup. Performance changed across CI cycles mainly because the amount of training data changed, rather than because of code evolution or tests being added and removed, and pre-training on other subjects before fine-tuning improved results. This supports two choices in this thesis: training $P$ on all accumulated history (expanding-window retraining) and falling back to a recency heuristic until enough failures have been observed.
- **Industrial selection.** The models of Machalica et al. [3] and Mehta et al. [4] (§2.1) belong to the same family but select tests rather than order them.

The failure model in this thesis is a gradient-boosted decision-tree classifier, as implemented in XGBoost [15].

### 2.5.2 Studies on RTPTorrent

Mattis et al. [18] built RTPTorrent after surveying the datasets used in regression test prioritization research and finding that many studies use few projects that rarely resemble real development. RTPTorrent contains 20 open-source Java programs, with version-control metadata, source code and test results from fine-grained automated builds over nine years of development history. It publishes baseline orders for every failing job, including recently-failed and two orders derived from a file–test failure matrix ("matrix-naive" and "matrix-conditional-prob"). Version 1.0 is archived on Zenodo [27].

Chojnacki and Madeyski [14] identified 324 TCP studies through a snowballing review and chose RTPTorrent because it was the only dataset they found that is backed by a methodological paper addressing dataset quality. On it they built TCPFramework and evaluated "approach combinators": training-free ensembles (mixers, interpolators and tiebreakers) that merge the orders produced by base approaches. Their baselines included ROCKET and an exponential-smoothing ordering after Kim and Porter. The combinators outperformed their base approaches on most of the 12 projects they could use, after excluding others for memory limits, missing commits or files, or an unavailable repository, and reduced regression-testing time by up to 2.7%. They proposed two metrics, rAPFDc and actual time reduction (ATR); ATR charges the time spent prioritizing against the time saved. They counted the APFD family only on failed CI cycles with at least six test cases, following Bagherzadeh et al. [28], and this thesis uses the same eligibility rule (§3.5). They also named two limitations of RTPTorrent that apply equally here: it contains only open-source Java projects, and it records tests at class rather than method granularity.

Among the studies reviewed in this chapter, the ML-based ones are evaluated on other datasets (industrial data, Apache Commons, or their own collections of open-source subjects), while the studies on RTPTorrent evaluate heuristic or training-free orderings. This review did not find a study that trains a supervised failure model on RTPTorrent and combines it with change relevance and execution cost under build-level temporal replay. That statement covers the sources consulted here; it is not a claim that no such study exists.

---

## 2.6 Evaluation Practice

### 2.6.1 Statistical Comparison

Prioritization metrics are bounded and skewed, and every technique is measured on the same jobs, so paired non-parametric tests fit them better than t-tests. Arcuri and Briand [29] give practical guidance for statistical tests in software-engineering experiments, recommending non-parametric tests and the Vargha–Delaney $A_{12}$ effect size [30], which estimates the probability that one technique scores higher than another. This thesis compares rankers job by job with the Wilcoxon signed-rank test [31] and reports $A_{12}$ alongside it. An ablation over several arms, baselines, metrics and projects runs many tests at once, so the headline comparisons are also corrected with Holm's step-down procedure [32], which controls the family-wise error rate and rejects at least as many hypotheses as the plain Bonferroni correction. Chapter 3 defines all three procedures.

### 2.6.2 Cost and Carbon Accounting

The studies reviewed above report their savings in different units: gains in a cost-aware metric [11], normalized time reduction [13], compute time [4], infrastructure cost [3], and actual time reduction net of prioritization time [14]. Turning time into energy and emissions needs a model of the hardware and the electricity grid. Lannelongue, Grealey and Inouye [33] estimate the carbon footprint of a computation from its running time, the power drawn by its processors and memory, the data centre's power usage effectiveness (PUE), and the carbon intensity of the grid. E7 uses the same structure in simplified form, with one effective power figure per runner that already includes PUE, under low, mid and high scenarios (§3.6, §4.7). None of the TCP studies reviewed here reports its savings as emissions.

---

## 2.7 Comparison with This Thesis

Four design criteria follow from the gaps above:

- **C1, language-neutrality.** The method needs only data that every Git repository and CI log provides: version history, file text, test identifiers, verdicts and durations. It needs no coverage instrumentation and no language-specific parser.
- **C2, strict temporal anti-leakage (`build_seq < b`).** A ranker scoring a job in build $b$ uses only builds with a smaller `build_seq`, never the concurrent sibling jobs of its own build. This is enforced by construction and checked by tests.
- **C3, modular ablation.** Each signal can be switched off on its own, and every combination is evaluated through the same ranker and harness, so the contribution of each signal can be measured.
- **C4, net cost/CO₂ accounting.** Savings are reported net of the prioritizer's own overhead and converted into money and emissions.

Table 2.1 maps the reviewed work against these criteria. Each cell summarises the paper's design and evaluation as described in its full text; the two rows marked † could be checked only against their abstracts. "Yes" means the paper meets the criterion as defined above, "Partial" that it meets part of it, "No" that its design rules the criterion out, "n/a" that the criterion does not apply to its setting, and "–" that the sources consulted do not describe it. C2 is deliberately strict: training on past data only is necessary but not sufficient, because the criterion also requires excluding jobs that run at the same time.

<!-- TODO(verify before submission): rows for Elbaum et al. 2014, Saha et al., Spieker et al., Mattis et al., RTPTorrent, Yaraghi et al., Zhao et al. and Chojnacki & Madeyski are still being checked against their full texts. Bertolino et al. and Mehta et al. (†) sit behind ACM's bot wall; their '–' cells come from the abstracts. -->

*Table 2.1: Prior work against the four design criteria of this thesis.*

| Work | Approach | Evaluation data | C1 Language-neutral | C2 Strict temporal anti-leakage | C3 Modular ablation | C4 Net cost / CO₂ |
|---|---|---|---|---|---|---|
| Rothermel et al., 2001 [5] | Total and additional coverage; fault-exposing potential | 8 C programs: 7 Siemens programs and Space | No: needs coverage instrumentation | n/a: program versions, not a CI history | No: nine stand-alone techniques compared as wholes | No: APFD ignores test cost |
| Elbaum et al., 2001 [12] | APFDc: cost- and severity-weighted metric | Case study on Space (6,218 lines of C) | n/a: a metric | n/a | n/a | Partial: test cost inside the metric |
| Kim & Porter, 2002 [7] | Exponentially smoothed execution history | Siemens programs and Space | Yes: execution history only | Partial: earlier sessions only, in a sequential setting | No: one history-based method compared against controls | Partial: effort counted as tests run, assuming uniform test cost |
| Marijan et al., 2013 (ROCKET) [8] | Weighted failure history, execution time, domain heuristics | Industrial video-conferencing software | Yes: verdicts and execution times only, no source code | Partial: priority uses only earlier executions; concurrent runs not addressed | No: evaluated only as a whole against manual and random orders | Partial: execution time inside the priority |
| Elbaum et al., 2014 [9] | Failure-history windows for selection and prioritization | Test results from Google | Yes: no coverage information | Partial: recent time windows of history | – | – |
| Saha et al., 2015 (REPiR) [10] | IR: version diff as query, tests as documents | 8 open-source Java projects | Yes: no profiling or static analysis | n/a: program versions | – | No: cost-unaware metric [11] |
| Spieker et al., 2017 (RETECS) [24] | Reinforcement learning on duration, last execution, failure history | 3 industrial case studies | Yes: test metadata only | Partial: learns online from previous CI cycles | – | – |
| Mattis et al., 2019; Mattis & Hirschfeld, 2020 [19], [20] | Lexical IR (TF-IDF, topic models) | Open-source Python projects | Yes: identifier tokens | – | – | – |
| Machalica et al., 2019 [3] | Learned test selection from historical outcomes | Facebook, in production | Partial: no coverage, but uses distances in the build-dependency graph | Partial: most recent week held out for testing; concurrent changes not addressed | Partial: leave-one-feature-out evaluation | Partial: infrastructure cost halved |
| Bertolino et al., 2020 [25] † | Ten ML algorithms: learning-to-rank and RL | Apache Commons subjects | – | – | Partial: analyses feature influence | – |
| Peng et al., 2020 [11] | IR, plus hybrids with execution time and failure frequency | 2,980 Travis CI jobs from 123 open-source Java projects | Partial: text-based IR, but some configurations parse Java ASTs | Partial: failure counts only from earlier jobs; sibling jobs not discussed | Yes: all seven combinations of IR score, execution time and failure frequency | Partial: cost-aware metric (APFDc) |
| Mattis et al., 2020 (RTPTorrent) [18] | Dataset; recently-failed and failure-matrix baselines | 20 open-source Java projects | Yes: history and file metadata | Partial: published baselines skip builds still running | – | – |
| Mehta et al., 2021 [4] † | Language-agnostic statistical test selection | 22 Microsoft repositories | Yes: only changed files and historical test outcomes | – | – | Partial: compute time and turnaround metrics |
| Yaraghi et al., 2023 [26] | Supervised ranking on a comprehensive CI feature set | 25 open-source systems | – | Partial: studies model decay over time | Partial: feature-impact analysis | Partial: data-collection time vs. effectiveness |
| Zhao et al., 2023 [13] | 11 ML-based TCP techniques compared | 11 open-source subjects | – | Partial: tracks performance across CI cycles | – | Partial: normalized time reduction |
| Chojnacki & Madeyski, 2026 [14] | Training-free combinators over heuristic base orders | 12 RTPTorrent projects | Partial: mostly history-based bases; one base embeds source code | – | Partial: combinators vs. their base approaches | Partial: ATR nets prioritization time |
| **This thesis** | $P$ (XGBoost on history) + $R$ (co-change, BM25, co-failure, path) + $C$ (duration), log-linear fusion | 3 RTPTorrent projects, plus 1 development project | Yes by design: naming rules optional and off; evaluated on Java only | Yes: `build_seq < b`, sibling jobs hidden, invariance tests | Yes: `p_only`, `p_r`, `p_c`, `p_r_c` and each $R$ component through one ranker | Yes: net of scoring and retraining (Git preprocessing not timed); USD and CO₂e in 3 scenarios; assumes fail-fast CI |

The table shows that each criterion is already met, at least in part, somewhere in the literature. Language-neutral signals from history and text are common (Kim & Porter, ROCKET, RETECS, REPiR, Mehta et al.). Learned methods are routinely trained on past cycles. Peng et al. already evaluate every combination of IR score, execution time and failure history in one scoring rule, Machalica et al. and Yaraghi et al. measure what parts of their feature sets contribute, and Chojnacki and Madeyski already charge prioritization time against the time saved. None of the reviewed works brings all four together on one public dataset. This thesis does not propose a new kind of signal. Its contribution is the combination: a learned failure model, language-neutral change relevance and execution cost, kept separable, evaluated under build-level replay with corrected statistics, and costed net of overhead in runner-minutes, money and CO₂e. Chapter 6 returns to these works when interpreting the results.
