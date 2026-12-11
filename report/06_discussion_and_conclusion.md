# Chapter 6: Discussion, Threats to Validity, and Conclusion

---

## 6.1 Key Findings and Design Synthesis

The ablation results across `okhttp`, `cloudify`, `titan`, and `HikariCP` validate the thesis's core premise: **separating $P$, $R$, and $C$ into independent, language-neutral signals reveals clear, project-dependent regimes where change relevance and cost meaningfully complement failure history.**

1. **Where Change Relevance ($R$) Dominates:** On repositories with strong lexical and structural coupling between source changes and test classes (`cloudify` and `okhttp`), adding $R$ produces the largest detection-order improvements. On `cloudify`, `p_r` lifts APFD by $+2.97\text{ pp}$ (`94.47%` $\rightarrow$ `97.44%`, $p = 3.17 \times 10^{-5}$) and APFDc by $+1.20\text{ pp}$ (`91.86%` $\rightarrow$ `93.06%`, $p = 6.15 \times 10^{-3}$), capturing `74.2%` of failures in the first `10%` of suite time. On `okhttp`, `p_r` lifts APFD to `94.93%` (`+1.07 pp` over `p_only`, `+2.08 pp` over `recently_failed`). Within $R$, point-in-time BM25 (`p_r_bm25`: `97.02%` on `cloudify`, `94.92%` on `okhttp`) and co-change (`p_r_co_change`: `75.44%` on `HikariCP`, `94.33%` on `okhttp`) carry the strongest individual signal, and combining all four language-neutral components outperforms every single sub-signal on `cloudify`.
2. **Where Execution Cost ($C$) Dominates:** When failing tests vary widely in duration (`HikariCP`: `88.8×` spread; `okhttp`: `661.0×` spread), incorporating $C$ systematically compresses time-weighted failure feedback. On `HikariCP`, `p_r_c` raises APFDc by $+19.27\text{ pp}$ (`62.88%` $\rightarrow$ `82.15%`, $p = 4.14 \times 10^{-3}$, $A_{12} = 0.72$ large) and cuts mean TTFF from `29.6 s` to `17.9 s`. On `okhttp`, `p_r_c` achieves the highest non-oracle APFDc (`88.67%`), lowest TTFF (`20.0 s`), and highest recall at `25%` (`89.8%`) and `50%` (`95.8%`).
3. **Why $P+R+C$ Leads Cross-Project Efficiency:** Across `okhttp`, `cloudify`, and `titan`, `p_r_c` achieves the best macro-average non-oracle **APFDc (`84.22%`, average rank `3.00`)** and lowest macro-average **TTFF (`170.1 s`** vs. `243.3 s` for `recently_failed` and `826.6 s` for `original`), proving that joint risk–relevance–cost prioritization generalizes across heterogeneous CI suites.
4. **Language-Neutral $R$ Matches Language-Specific Heuristics:** Toggling on Java-specific class-naming rules (`configs/naming/java.yaml`) yields virtually identical metrics to language-neutral $R$ across all four repositories ($\le 0.04\text{ pp}$ difference in APFD/APFDc). Consequently, repository-native signals (co-change, diff-to-test BM25, co-failure, path tokens) eliminate the engineering burden of language-specific AST/naming adapters.

---

## 6.2 Trade-Offs and Boundary Behavior

- **Position-Weighted APFD vs. Duration-Weighted APFDc (`okhttp`):** On `okhttp`, `p_r_c` improves APFDc (`+0.70 pp`) and TTFF (`-0.62 s`) while lowering position-based APFD (`-1.82 pp`, $p = 4.18 \times 10^{-8}$). This reflects an expected optimization trade-off: tuning $(\beta, \gamma, \varepsilon)$ on validation APFDc favors promoting fast, medium-risk tests ahead of slow, high-risk tests, shortening runner wall-clock time at the expense of raw test-index position.
- **Small Validation Windows and Lower-Grid Pinning (`titan`):** With only `24` eligible validation jobs in `titan`, combined $R$ and $C$ did not improve validation APFDc over $P$ alone (`74.24%`), pinning $\beta$ and $\gamma$ to the lower grid floor (`0.01`). Even with minimal $\beta$ and $\gamma$, `p_r_c` reduces `titan` mean TTFF by **`215.4 s`** compared to `recently_failed` (`480.1 s` vs. `695.5 s`) and saves **`272.8` gross runner-minutes** over `recently_failed` (`2,339.4` net minutes over `original`), although `recently_failed` retains higher APFD/APFDc on `titan` because `p_only` underperformed on `titan`'s sparse build history (`384` builds).
- **Offender Saturation (`cloudify`):** On `cloudify`'s `101` offender test jobs, `recently_failed` (`98.96%` APFD) and `p_only` (`98.93%`) sit within `0.10 pp` of the `99.03%` optimal ceiling, leaving virtually no room for further improvement (`p_r_c` scores `98.54%`).
- **Amortized Overhead Is Negligible Relative to Savings:** Even when charging scoring latency (`0.61–6.41 ms/job`) and XGBoost retraining (`0.15–0.73 s/fit`) across all `6,006` passing and failing test-split jobs (`1.68 min` total overhead), break-even failure rates remain `0.0002%–0.046%`—far below real CI failure rates (`5.90%–18.45%`).

---

## 6.3 Threats to Validity

- **Internal Validity:**
  - *Order independence assumption:* Historical replay assumes test class pass/fail outcomes and durations are invariant to execution order; hidden order-dependent tests in a live CI environment could behave differently when reordered.
  - *Flaky tests and missing commit metadata:* RTPTorrent logs single-run Travis verdicts without automated retry labels, so transient flakiness adds noise to `P` and `co_failure`. Additionally, `0.3%` of `okhttp` commits are absent from the archived bare Git repository (handled via path-token fallback), and `43.7%` of raw `okhttp` CSV jobs lacked commit mappings in `tr_all_built_commits.csv` and were excluded prior to Gate 1.
  - *Cross-platform XGBoost variance:* As recorded in Gate 2, identical XGBoost settings vary by up to `±0.7–0.9` APFD points across random seeds or CPU architectures (`arm64` vs. `x86_64`); all reported tables come from a single deterministic macOS (`arm64`) environment with `n_jobs=1` and `random_state=0`.
- **External Validity:**
  - All four evaluated repositories are open-source Java/Maven projects from Travis CI (2007–2016). Although every core component in `P`, $R$, and $C$ is language-neutral, empirical validation on Python (`pytest`), JavaScript (`Jest`), and multi-language monorepos remains future work.
  - RTPTorrent records tests at the **test-class** granularity rather than individual test methods; finer-grained method prioritization could alter cost/relevance trade-offs.
- **Construct Validity:**
  - Runner pricing (`\$0.008–\$0.032/min`), server power with PUE (`20–90 W`), and grid carbon intensity (`150–480 gCO2e/kWh`) represent modeled external assumptions rather than direct hardware power telemetry from the original Travis CI builds; reporting `low / mid / high` sensitivity ranges bounds this uncertainty.

---

## 6.4 Conclusion and Future Work

This thesis demonstrated that a modular, leakage-free, language-neutral prioritization pipeline (`P + R + C`) can consistently accelerate failure discovery (`84.22%` macro-APFDc, `170.1 s` macro-TTFF) and save substantial CI time, compute spend, and carbon (`2,687.8` net runner-minutes, `\$21.50–\$86.01`, `0.1344–1.9352 kg CO₂e`) while keeping ML overhead to `1.68 min` across `6,006` jobs.

Future extensions building directly on the locked `tcp.core` layer (`docs/PRODUCT.md`, `docs/PLAN.md`) include:
1. **Safe Test Selection via Adaptive Conformal Inference (E7a / E7b):** Moving beyond `order` and `failfast` policies by stopping execution once the remaining cumulative failure probability drops below an adaptive conformal threshold $\tau_t$ calibrated to bound long-run missed-failure rates (e.g., $\alpha = 5\%$), paired with $\varepsilon$-exploration on skipped tests to prevent label starvation.
2. **Zero-Server Open-Source CI Product (`v0.1`–`v0.3`):** Packaging `tcp.core` with a JUnit XML ingestor, SQLite CI-cache store, `pytest` / `Jest` / JUnit 5 runner adapters, an on-PR incremental diff/blob indexer, and a GitHub Action posting per-PR savings summaries—requiring no external SaaS servers so proprietary source code never leaves the repository.
3. **Semantic Code Embeddings & Flaky-Test Quarantine:** Evaluating lightweight local code embeddings alongside BM25 for $R$, and automatically down-weighting tests whose verdicts flip without corresponding code changes.
