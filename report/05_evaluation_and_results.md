# Chapter 5: Experimental Evaluation and Results

This chapter presents the empirical evaluation across all five thesis experiments (`E1`, `E2`, `E4`, `E6`, and `E7`), grounded in the locked Gate 4 CSV artifacts (`results/*.csv`) and publication figures (`report/figures/*.png`).

---

## 5.1 Dataset Feasibility and Temporal Splits (Gate 1)

Four RTPTorrent v1.0 projects were evaluated against the Gate 1 data quality criteria (`results/phase1_join_report.md`):

| Criterion | Gate 1 Bar | `okhttp` | `cloudify` | `titan` | `HikariCP` |
|---|---:|---:|---:|---:|---:|
| Jobs kept (with commit mapping) | — | 5,497 (56.3%) | 4,973 (95.5%) | 941 (87.5%) | 1,577 (94.9%) |
| Inferred builds (jobs / build) | — | 3,043 (1.8) | 4,971 (1.0) | 384 (2.5) | 1,518 (1.0) |
| Commits found in Git repo | ≥ 95% | 99.7% (pass) | 100.0% (pass) | 100.0% (pass) | 100.0% (pass) |
| Jobs with changed files | ≥ 70% | 93.7% (pass) | 99.1% (pass) | 99.5% (pass) | 98.9% (pass) |
| Failing jobs | ≥ 100 | 779 (pass) | 496 (pass) | 254 (pass) | 125 (pass) |
| Median distinct test classes / job | ≥ 20 | 47 (pass) | 49 (pass) | 38 (pass) | **14 (FAIL)** |
| Raw durations > 0 s | ≥ 80% | 91.6% (pass) | 95.9% (pass) | 96.3% (pass) | 95.5% (pass) |
| Duration spread ($p_{90}/p_{10}$) | > 5× | 661.0× (pass) | 228.2× (pass) | 469.2× (pass) | 88.8× (pass) |
| Sampled jobs in commit-date order | ≥ 90% | 98.0% (pass) | 100.0% (pass) | 100.0% (pass) | 100.0% (pass) |
| Travis builds split by inference | 0 | 0 (pass) | 0 (pass) | 0 (pass) | 0 (pass) |
| **Gate 1 Verdict** | **All** | **PASS** | **PASS** | **PASS** | **FAIL (Dev)** |

`HikariCP` fails the median test-class bar (`14 < 20`, because several classes were logged twice per job before deduplication) and therefore serves strictly as the fast development and smoke-test project. The three projects passing all Gate 1 checks—`okhttp`, `cloudify`, and `titan`—form the formal benchmark.

Counting the chronological 60/10/30 split in eligible failing jobs (`has_failure` and `n_tests >= 6`, `split_by="eligible"`), the test split comprises:
- **`okhttp`:** 215 eligible failing jobs (68 offenders) out of 3,070 total test-split jobs (`7.00%` fail rate; train: 430 eligible / 2,137 total, val: 72 / 290).
- **`cloudify`:** 149 eligible failing jobs (101 offenders) out of 2,524 total test-split jobs (`5.90%` fail rate; train: 298 / 2,253, val: 49 / 196).
- **`titan`:** 76 eligible failing jobs (22 offenders) out of 412 total test-split jobs (`18.45%` fail rate; train: 154 / 487, val: 24 / 42).
- **`HikariCP` (dev):** 32 eligible failing jobs (13 offenders) out of 474 total test-split jobs (`6.75%` fail rate; train: 64 / 1,066, val: 11 / 37).

---

## 5.2 Baseline Comparison (E1)

Table 5.2 summarizes the E1 test-split comparison (`results/e1_baselines.csv`) across baselines (`original`, `random` 10-seed mean, `shortest_first`, `recently_failed`, RTPTorrent's published matrix orders), `p_only` (XGBoost on the 15 history features), and the `optimal` oracle ceiling:

| Project | Ranker | APFD % | APFDc % | TTFF (s) | R@25% |
|---|---|---:|---:|---:|---:|
| **okhttp** *(n=215)* | `original` | 55.09 | 55.34 | 61.8 | 10.2 |
| | `random` | 50.00 | 49.83 | 69.0 | 25.0 |
| | `shortest_first` | 10.77 | 60.78 | 56.6 | 28.1 |
| | `published matrix-naive` | 79.34 | 74.03 | 37.3 | 67.4 |
| | `published matrix-conditional-prob` | 75.09 | 70.93 | 41.4 | 57.7 |
| | `recently_failed` | 92.85 | 87.59 | 21.5 | 88.1 |
| | `p_only` | **93.85** | **87.97** | **20.6** | **88.4** |
| | `optimal` | 98.89 | 95.22 | 12.1 | 99.5 |
| **cloudify** *(n=149)* | `original` | 15.04 | 12.30 | 90.8 | 0.0 |
| | `random` | 49.07 | 48.61 | 54.3 | 26.9 |
| | `shortest_first` | 11.42 | 53.22 | 42.0 | 7.7 |
| | `published matrix-naive` | 73.63 | 71.09 | 29.2 | 67.1 |
| | `published matrix-conditional-prob` | 68.57 | 65.68 | 34.0 | 60.4 |
| | `recently_failed` | 92.49 | 88.78 | 12.8 | 85.2 |
| | `p_only` | **94.47** | **91.86** | **11.0** | **88.3** |
| | `optimal` | 98.97 | 96.00 | 7.5 | 94.6 |
| **titan** *(n=76)* | `original` | 17.11 | 20.80 | 2327.1 | 3.9 |
| | `random` | 52.00 | 52.28 | 1325.4 | 28.1 |
| | `shortest_first` | 20.94 | 63.21 | 1229.1 | 30.5 |
| | `published matrix-naive` | 42.04 | 43.75 | 1745.6 | 32.5 |
| | `published matrix-conditional-prob` | 28.32 | 32.34 | 2122.2 | 18.9 |
| | `recently_failed` | **78.26** | **76.17** | 695.5 | **73.9** |
| | `p_only` | 77.64 | 70.82 | **491.4** | 60.1 |
| | `optimal` | 97.40 | 96.88 | 97.1 | 97.4 |

**Gate 2 Outcome:** `p_only` decisively outperforms `random` on all three projects ($p \le 5.4 \times 10^{-10}$, Vargha–Delaney $A_{12} \in [0.83, 0.98]$, large). However, against `recently_failed`, `p_only` is statistically level ($p = 0.074$ on `okhttp`, $0.97$ on `cloudify`, $0.22$ on `titan`), losing on more individual jobs than it wins (`27/49`, `12/24`, `23/37`). History features alone cannot see which files today's commit changed or how long each test takes, which motivates testing whether `R` and `C` add signal (E2).

---

## 5.3 Signal Ablation & Optional Naming Rules (E2)

### Validation-Tuned Fusion Weights
With $\alpha = 1.0$ fixed for scale invariance, validation grid search (`results/e2_tuned_weights.csv`) selected:

| Project | `p_r` $(\beta, \varepsilon)$ | `p_c` $(\gamma)$ | `p_r_c` $(\beta, \gamma, \varepsilon)$ | Boundary Status (`p_r_c`) |
|---|---|---|---|---|
| `okhttp` | `(1.0, 1e-4)` | `(0.05)` | `(0.05, 0.1, 1e-4)` | `eps=min(0.0001)` |
| `cloudify` | `(2.0, 1e-4)` | `(0.01)` | `(2.0, 0.01, 1e-4)` | `eps=min(0.0001), gamma=min(0.01)` |
| `titan` | `(0.01, 1e-4)` | `(0.01)` | `(0.01, 0.01, 1e-4)` | `beta=min(0.01), eps=min(0.0001), gamma=min(0.01)` |
| `HikariCP` *(dev)* | `(0.25, 1e-2)` | `(4.0)` | `(2.0, 1.0, 1e-2)` | `eps=max(0.01)` |

### Main Ablation Results & Statistical Significance
Exact E1 parity was verified (`|ΔAPFD| <= 0.0037 pp`, `ΔTTFF = 0.0 s`). Across the test split (`results/e2_ablation.csv`, `results/e2_ablation_stats.csv`):

| Project | Ranker | APFD % | APFDc % | TTFF (s) | R@10% | R@25% | R@50% | Mean / p95 (ms/job) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **okhttp** *(n=215)* | `recently_failed` | 92.85 | 87.59 | 21.5 | **20.9** | 88.1 | 93.0 | 0.01 / 0.02 |
| | `p_only` | 93.85 | 87.97 | 20.6 | 20.0 | 88.4 | 94.9 | 0.20 / 0.33 |
| | `p_r` | **94.93** | 87.31 | 21.3 | 17.2 | 86.0 | 94.4 | 1.57 / 3.24 |
| | `p_c` | 92.65 | 88.47 | 20.1 | **20.9** | 89.3 | 95.3 | 0.40 / 0.97 |
| | `p_r_c` | 92.04 | **88.67** | **20.0** | 20.5 | **89.8** | **95.8** | 6.41 / 21.84 |
| **cloudify** *(n=149)* | `recently_failed` | 92.49 | 88.78 | 12.8 | 72.5 | 85.2 | 87.9 | 0.03 / 0.02 |
| | `p_only` | 94.47 | 91.86 | 11.0 | 71.8 | 88.3 | 90.9 | 0.24 / 0.36 |
| | `p_r` | **97.44** | **93.06** | **10.3** | **74.2** | **89.3** | **91.3** | 1.08 / 2.61 |
| | `p_c` | 94.44 | 91.88 | 11.0 | 71.8 | 88.3 | 90.9 | 0.26 / 0.40 |
| | `p_r_c` | 97.40 | 93.05 | **10.3** | **74.2** | **89.3** | **91.3** | 1.09 / 2.42 |
| **titan** *(n=76)* | `recently_failed` | **78.26** | **76.17** | 695.5 | **45.4** | **73.9** | **79.6** | 0.02 / 0.02 |
| | `p_only` | 77.64 | 70.82 | 491.4 | 43.0 | 60.1 | 70.8 | 0.21 / 0.31 |
| | `p_r` | **77.75** | **70.98** | **480.1** | 43.0 | 60.1 | 70.8 | 1.07 / 2.37 |
| | `p_c` | 77.05 | 70.89 | 491.8 | 43.0 | 60.1 | 70.8 | 0.24 / 0.34 |
| | `p_r_c` | 77.06 | 70.95 | **480.1** | 43.0 | 60.1 | 70.8 | 1.14 / 2.44 |
| **HikariCP** *(dev, n=32)* | `p_only` | 66.39 | 62.88 | 29.6 | 19.1 | 40.2 | 68.8 | 0.17 / 0.23 |
| | `p_r` | **69.54** | 65.19 | 27.7 | 24.2 | 43.8 | 68.3 | 0.61 / 1.21 |
| | `p_r_c` | 48.04 | **82.15** | **17.9** | **52.6** | **63.5** | **87.7** | 0.63 / 1.20 |

Paired Wilcoxon signed-rank tests (`p_r`, `p_c`, `p_r_c` vs. `p_only`; raw two-sided $p$, with Holm-adjusted $p_{\text{adj}}$ from the family defined below):
- **`cloudify`:** The APFD gains of `p_r` ($+2.97\text{ pp}$, $p = 3.17 \times 10^{-5}$, $p_{\text{adj}} = 1.65 \times 10^{-3}$) and `p_r_c` ($+2.93\text{ pp}$, $p = 4.00 \times 10^{-5}$, $p_{\text{adj}} = 2.04 \times 10^{-3}$) survive Holm correction. The APFDc gains ($+1.20$ / $+1.19\text{ pp}$, $p = 6.15 \times 10^{-3}$ / $7.19 \times 10^{-3}$) and TTFF reductions ($-0.69\text{ s}$, $p = 1.67 \times 10^{-2}$ / $1.89 \times 10^{-2}$) are significant only before correction ($p_{\text{adj}} \ge 0.29$).
- **`okhttp`:** `p_r_c` raises APFDc by $+0.70\text{ pp}$ vs. `p_only` ($p = 0.102$) and $+1.08\text{ pp}$ vs. `recently_failed` ($p = 0.256$) while reducing TTFF to `20.0 s` ($-0.62\text{ s}$ vs. `p_only`, $-1.51\text{ s}$ vs. `recently_failed`); none of these differences is significant. The accompanying $-1.82\text{ pp}$ loss in position-based APFD vs. `p_only` is significant ($p = 4.18 \times 10^{-8}$, $p_{\text{adj}} = 2.25 \times 10^{-6}$; 5 wins vs. 42 losses), as is the $-0.81\text{ pp}$ APFD loss vs. `recently_failed` ($p_{\text{adj}} = 0.016$).
- **`HikariCP`** *(development project, outside the Holm family)*: `p_r_c` improves APFDc by $+19.27\text{ pp}$ over `p_only` ($p = 4.14 \times 10^{-3}$, $A_{12} = 0.72$ large), but APFD falls by $18.35\text{ pp}$ to `48.04%`, below `random` (`50.02%`). Six of its 32 test jobs have at least half of their test classes failing.

#### Multiple-Comparison Correction (Holm–Bonferroni)

The headline family covers every comparison of `p_r`, `p_c`, and `p_r_c` against `p_only` and `recently_failed` on APFD, APFDc, and TTFF for the three main projects (failing jobs): $3 \times 2 \times 3 \times 3 = 54$ paired Wilcoxon tests from `results/e2_ablation_stats.csv`, which holds 384 tests in total. The adjusted values are computed by `scripts/report_tables.py` (→ `results/e2_holm_and_naming.csv`). Of the 14 comparisons with raw $p < 0.05$, five survive Holm correction:

| Project | Metric | Ranker | Baseline | Mean Δ | Wins / Losses | Raw $p$ | Holm $p_{\text{adj}}$ |
|---|---|---|---|---:|---:|---:|---:|
| `okhttp` | APFD | `p_r_c` | `p_only` | −1.82 pp | 5 / 42 | $4.18 \times 10^{-8}$ | $2.25 \times 10^{-6}$ |
| `okhttp` | APFD | `p_c` | `p_only` | −1.21 pp | 3 / 27 | $3.79 \times 10^{-6}$ | $2.01 \times 10^{-4}$ |
| `cloudify` | APFD | `p_r` | `p_only` | +2.97 pp | 32 / 11 | $3.17 \times 10^{-5}$ | $1.65 \times 10^{-3}$ |
| `cloudify` | APFD | `p_r_c` | `p_only` | +2.93 pp | 32 / 12 | $4.00 \times 10^{-5}$ | $2.04 \times 10^{-3}$ |
| `okhttp` | APFD | `p_r_c` | `recently_failed` | −0.81 pp | 23 / 67 | $3.13 \times 10^{-4}$ | $1.57 \times 10^{-2}$ |

The only gains that survive correction are the `cloudify` APFD gains from adding $R$. The other three surviving results are APFD losses on `okhttp` when cost is added, the position-versus-time trade-off discussed in §6.2. After correction, no fusion arm significantly outperforms `recently_failed` on any main project. In particular, `p_r_c`'s `titan` TTFF reduction versus `recently_failed` ($-215.4\text{ s}$ on average) is not significant ($p = 0.73$; shorter TTFF on 36 jobs, longer on 32).

**Offenders (new regressions).** Adding $R$ does not help on the offender subset of the main projects (`results/e2_ablation.csv`, `results/e2_ablation_stats.csv`): on `cloudify`, `p_r` lowers offender APFD from `98.93%` to `98.56%` (0 wins, 9 losses, raw $p = 0.0039$); on `okhttp`, `p_r_c` is worse than `p_only` on 17 of the 18 offender jobs where they differ; and on `titan`, `recently_failed` leads every model arm (`89.96%` vs. ≈`79.7%` APFD, `87.98%` vs. ≈`68.3%` APFDc). Only `HikariCP` shows an offender gain for `p_r` ($+4.8\text{ pp}$, raw $p = 0.0078$).

### $R$-Component Breakdown & Optional Naming Rules
Comparing language-neutral `p_r` against `p_r_naming` (`configs/naming/java.yaml` enabled) and individual $R$ components (`results/e2_ablation.csv`):

| Project | `p_r` (lang-neutral) APFD / APFDc | `p_r_naming` (Java) APFD / APFDc | Strongest Individual $R$ Signal |
|---|---:|---:|---|
| `okhttp` | **94.93% / 87.31%** | 94.88% / 87.20% | `p_r_bm25` (94.92% APFD), `p_r_co_change` (88.29% APFDc) |
| `cloudify` | 97.44% / **93.06%** | **97.48%** / **93.06%** | `p_r_bm25` (97.02% APFD / 92.89% APFDc) |
| `titan` | **77.75% / 70.98%** | **77.75% / 70.98%** | `p_r_path` (78.27% APFD / 73.23% APFDc) |
| `HikariCP` | **69.54% / 65.19%** | 69.47% / 64.96% | `p_r_co_change` (75.44% APFD / 68.00% APFDc) |

Adding the optional Java naming rules (`p_r_naming`) changes APFD/APFDc by at most `0.23 pp` (`≤ 0.11 pp` on the three main projects: `okhttp` `0.05` / `0.11 pp`, `cloudify` `0.04` / `0.00 pp`, `titan` `0.00` / `0.00 pp`; `HikariCP` `0.07` / `0.23 pp`). The rules rarely fire on RTPTorrent: re-applying `configs/naming/java.yaml` to the test-split runs with the same `TestChange` component E2 uses (`scripts/report_tables.py` → `results/e2_holm_and_naming.csv`), `name_match` is non-zero on only `0.34–1.81%` of runs, and on `0/164` failing runs on `titan`, `1/219` on `okhttp`, and `8/159` on `cloudify` (`2/134` on `HikariCP`). The small difference therefore shows that the language-neutral components do not rely on naming rules in these Java projects; it does not by itself show that $R$ generalizes to other languages. The table also shows that the equal-weight four-component mean is not always the strongest form of $R$: a single component beats it on `okhttp` APFDc (`co_change`), `titan` (`path_sim`), and `HikariCP` (`co_change`), and only on `cloudify` does the combination beat every component (§6.1).

![E2 Signal Ablation Across Projects](figures/e2_ablation.png)
*Figure 5.1: Comparison of `recently_failed`, `p_only`, `p_r` (language-neutral), `p_r_naming` (Java rules), `p_c`, and `p_r_c` on APFDc (%) and mean TTFF (s) (`report/figures/e2_ablation.png`).*

---

## 5.4 Time-Budget Recall Curves (E4) and Cross-Project Generalization (E6)

Evaluating 15 suite-time budgets from `5%` to `100%` (`results/e4_budget.csv`, `0.0050 pp` parity against E2 at 10/25/50%):
- **`okhttp`:** `p_r_c` reaches `89.8%` failure recall within `25%` of suite time and `95.8%` within `50%`, leading all non-oracle methods on curve AUC (`87.3%` vs. `recently_failed` `86.2%`, `p_only` `86.6%`, `original` `53.6%`).
- **`cloudify`:** `p_r` (`92.0%` AUC) and `p_r_c` (`91.9%` AUC) capture `74.2%` of failures in just `10%` of suite time and `89.3%` in `25%` (versus `0.0%` for `original` at both thresholds and `72.5%` / `85.2%` for `recently_failed`).
- **`titan`:** `recently_failed` leads on recall AUC (`76.6%`, `R@25% = 73.9%`) while `p_r` / `p_r_c` (`71.1%` AUC, `R@25% = 60.1%`) still substantially beat `original` (`21.3%` AUC) and `random` (`52.1%` AUC).

![E4 Time-Budget Recall Curves](figures/e4_budget.png)
*Figure 5.2: Failure recall across `5%–100%` suite time budgets on `okhttp`, `cloudify`, and `titan` (`report/figures/e4_budget.png`).*

Aggregating across all three Gate 1 projects (`results/e6_macro_summary.csv`):

| Ranker | Macro APFD % | Macro APFDc % | Macro TTFF (s) | Macro R@25% | Avg APFD Rank | Avg APFDc Rank |
|---|---:|---:|---:|---:|---:|---:|
| `original` | 29.08 | 29.48 | 826.6 | 4.7 | 10.00 | 10.67 |
| `random` | 50.36 | 50.24 | 482.9 | 26.6 | 8.67 | 9.67 |
| `shortest_first` | 14.38 | 59.07 | 442.6 | 22.1 | 10.67 | 8.33 |
| `published matrix-naive` | 65.00 | 62.96 | 604.1 | 55.7 | 7.33 | 7.67 |
| `published matrix-conditional-prob` | 57.33 | 56.32 | 732.6 | 45.6 | 8.33 | 8.67 |
| `recently_failed` | 87.87 | 84.18 | 243.3 | **82.4** | 4.00 | 4.33 |
| `p_only` | 88.65 | 83.55 | 174.3 | 78.9 | 3.67 | 5.00 |
| `p_r` | **90.04** | 83.78 | 170.6 | 78.5 | **2.33** | 3.67 |
| `p_c` | 88.05 | 83.74 | 174.3 | 79.2 | 5.33 | 4.00 |
| `p_r_c` | 88.83 | **84.22** | **170.1** | 79.7 | 4.67 | **3.00** |
| `optimal` *(ceiling)* | 98.42 | 96.04 | 38.9 | 97.2 | 1.00 | 1.00 |

On macro APFDc, `p_r_c` (`84.22%`) and `recently_failed` (`84.18%`) are at parity (`0.04 pp`), and `recently_failed` keeps the best non-oracle macro R@25% (`82.4%`). Every history-based arm clearly outperforms `original` (`29.08%` APFD, `826.6 s` TTFF) and `random` (`50.36%` APFD). Macro TTFF is dominated by `titan`, whose per-job TTFFs are more than an order of magnitude larger than those of `okhttp` and `cloudify`, so the `p_r_c` TTFF lead mostly reflects `titan`, where it is not statistically significant (§5.3).

---

## 5.5 Fail-Fast CI Time, Runner Spend, and $\text{CO}_2$ Savings (E7)

Charging per-job scoring latency (`mean_latency_ms`) plus measured XGBoost retraining time (`0.652 s/fit` on `okhttp`, `0.726 s/fit` on `cloudify`, `0.147 s/fit` on `titan`, amortized every 50 jobs) across **all** test-split jobs (`6,006` total jobs across the 3 main projects), Table 5.5 reports gross and net fail-fast savings (`results/e7_cost.csv`):

| Project (fail / total) | Ranker | Gross vs. Orig (min) | Gross vs. RF (min) | Overhead (min) | Net vs. Orig (min) | Net USD (Low / Mid / High) | Net $\text{kg CO}_2\text{e}$ (Low / Mid / High) | Break-even Fail % |
|---|---|---:|---:|---:|---:|---|---|---:|
| **okhttp** *(215 / 3,070)* | `recently_failed` | 144.6 | 0.0 | 0.00 | 144.6 | \$1.16 / \$2.31 / \$4.63 | 0.0072 / 0.0412 / 0.1041 | 0.000% |
| | `p_only` | 147.8 | 3.2 | 0.68 | 147.1 | \$1.18 / \$2.35 / \$4.71 | 0.0074 / 0.0419 / 0.1059 | 0.032% |
| | `p_r_c` | **150.0** | **5.4** | 1.00 | **149.0** | **\$1.19 / \$2.38 / \$4.77** | **0.0075 / 0.0425 / 0.1073** | 0.046% |
| **cloudify** *(149 / 2,524)* | `recently_failed` | 193.8 | 0.0 | 0.00 | 193.8 | \$1.55 / \$3.10 / \$6.20 | 0.0097 / 0.0552 / 0.1396 | 0.000% |
| | `p_only` | 198.2 | 4.4 | 0.62 | 197.6 | \$1.58 / \$3.16 / \$6.32 | 0.0099 / 0.0563 / 0.1423 | 0.018% |
| | `p_r_c` | **199.9** | **6.1** | 0.66 | **199.3** | **\$1.59 / \$3.19 / \$6.38** | **0.0100 / 0.0568 / 0.1435** | 0.019% |
| **titan** *(76 / 412)* | `recently_failed` | 2,066.7 | 0.0 | 0.00 | 2,066.7 | \$16.53 / \$33.07 / \$66.13 | 0.1033 / 0.5890 / 1.4880 | 0.000% |
| | `p_only` | 2,325.1 | 258.5 | 0.02 | 2,325.1 | \$18.60 / \$37.20 / \$74.40 | 0.1163 / 0.6627 / 1.6741 | 0.000% |
| | `p_r_c` | **2,339.5** | **272.8** | 0.03 | **2,339.4** | **\$18.72 / \$37.43 / \$74.86** | **0.1170 / 0.6667 / 1.6844** | 0.000% |

Across all `6,006` test-split jobs (`440` failing), `p_r_c` saves **2,687.8 net runner-minutes** (`~44.8` runner-hours, `$21.50–$86.01`, `0.1344–1.9352 kg CO₂e`) over the original CI order and **+284.3 gross runner-minutes** (`~4.7` hours) over `recently_failed`, while incurring only **`1.68 min`** total ranker overhead. Break-even failure rates (`0.0002%–0.046%`) lie two to five orders of magnitude below observed failure rates (`5.90%–18.45%`).

**Attribution.** Almost all of this saving comes from reordering by failure history rather than from $R$ and $C$: `p_only` alone nets `2,669.9` minutes (`99.3%` of `p_r_c`'s `2,687.8`), and the non-ML `recently_failed` heuristic nets `2,405.1` minutes (`89.5%`). `titan`'s long-running suites contribute `87%` of `p_r_c`'s net saving (`2,339.4` minutes) and `272.8` of the `284.3` gross minutes gained over `recently_failed`; that per-job `titan` TTFF difference is not statistically significant (§5.3). All savings assume fail-fast CI, and the overhead covers model scoring and XGBoost retraining only, not the Git diff/blob preprocessing behind $R$, so the break-even rates are lower bounds (§6.3).

![E7 Net Runner-Minutes, Spend, and Carbon Savings](figures/e7_cost.png)
*Figure 5.3: Net runner-minutes saved after overhead (`p_only` vs. `p_r_c` over `original` and `recently_failed`) and `low / mid / high` USD and $\text{kg CO}_2\text{e}$ sensitivity (`report/figures/e7_cost.png`).*

---

## 5.6 Qualitative Case Study (`tcp rank` CLI)

Build `72150503` (`build_seq 1489`) lies in the `HikariCP` test split and is an offender job (`is_offender = True`), so it was used neither for training nor for weight tuning.

Running `tcp rank --project HikariCP --build 72150503 --top 5` demonstrates end-to-end explainable prioritization using validation-tuned weights ($\alpha=1.0, \beta=2.0, \gamma=1.0, \varepsilon=0.01$) and strict `< build_seq` replay (`build_seq 1489`):

```text
Project: HikariCP | build 72150503 (build_seq 1489) | weights (tuned): alpha=1.0 beta=2.0 gamma=1.0 eps=0.01

Job 72150503 | commit 0dbdc47f | 21 tests | 6 changed files
  rank |   score | test_id                              | reason
  -----+---------+--------------------------------------+-----------------------------------------
     1 |  -0.096 | com.zaxxer.hikari.TestValidation     | 6.9% fail risk, test file changed, 0.04 s
     2 |  -0.444 | com.zaxxer.hikari.TestConcurrentBag  | 14% fail risk, path overlap (0.50), 0.02 s
     3 |  -0.454 | com.zaxxer.hikari.UnwrapTest         | 11% fail risk, path overlap (0.60), 0.02 s
     4 |  -0.704 | com.zaxxer.hikari.JdbcDriverTest     | 13% fail risk, path overlap (0.50), 0.03 s
     5 |  -1.650 | com.zaxxer.hikari.TestPropertySetter | 8.5% fail risk, path overlap (0.50), 0.03 s
```

In the ground-truth CI run (`test_runs.parquet`), `com.zaxxer.hikari.TestValidation` was originally positioned at `orig_index = 9` (10th in the suite) and was the failing test class. Because it had a moderate risk score (`0.069`), direct file-change relevance (`co_change = 1.0`, `bm25_sim = 1.0`), and minimal execution cost (`0.04 s`), `p_r_c` promoted it directly to **Rank 1** with an auditable one-line explanation. The CLI prints this $P$ value as "6.9% fail risk", but $P$ is an uncalibrated risk score (§4.3), so it should be read as `0.069` rather than as a 6.9% probability; the output above is reproduced verbatim from the frozen CLI.

Ranks 2–5 all cite `path overlap (0.50–0.60)`. Every `HikariCP` test path shares the package tokens `com`, `zaxxer`, and `hikari` with the changed source files, so `path_sim` is nearly constant across the tests of this job: the label reflects the shared package prefix rather than a specific link between each test and the change.
