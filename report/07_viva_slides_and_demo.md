# Viva Presentation Deck (12 Slides) & 3-Minute Demo Script

---

## Part 1 — 12-Slide Viva Presentation Outline

### Slide 1 — Title, Motivation & Problem Statement
- **Visual / Layout:** Clean title slide with CI pipeline bottleneck graphic (`Commit -> Full Suite Run -> Late Failure Discovery -> Wasted Time, Spend & CO2`) + one-line takeaway: *"Run the tests most likely to catch this commit's bug, cheapest first, in any language."*
- **Key Points:**
  - Modern CI executes the entire test suite on every commit; when failing tests run near the end, developers wait minutes to hours (`2,327 s` average TTFF in `titan`'s original CI order).
  - Unprioritized runs waste cloud runner minutes, operational budget, and datacenter energy.
  - Project scope: Cost-aware, change-aware ML Test Case Prioritization (TCP) evaluated on RTPTorrent v1.0.
- **Speaker Notes (35s):**
  > "Good morning. In continuous integration, running a project's full test suite on every commit means developers often wait until the very end of a build to discover a regression—over 38 minutes on average in projects like `titan`. That wastes developer time, CI spend, and energy. My final-year project addresses this by reordering tests per CI job so tests most likely to catch the current commit's bug run first and cheapest first, without language-specific tooling."

---

### Slide 2 — Research Gap & Objectives
- **Visual / Layout:** Comparison matrix (`Coverage-based tools` vs. `Language-specific AST/naming` vs. `History-only TCP` vs. `Our P+R+C Approach`).
- **Key Points:**
  - Coverage/AST tools (`testmon`, `Skippy`) require per-language instrumentation; SaaS tools raise code-privacy concerns.
  - History-only ML models (`P` alone) cannot see which files today's commit changed and ignore test runtime cost.
  - **Four Objectives:** (1) Leakage-free temporal evaluation; (2) Modular, language-neutral $P$, $R$, $C$ signals; (3) Explainable log-linear fusion; (4) Rigorous E2 ablation and net-of-overhead cost/$\text{CO}_2$ accounting.
- **Speaker Notes (35s):**
  > "Existing solutions fall into two gaps: either they require heavy per-language coverage instrumentation or proprietary SaaS servers, or they rely solely on past failures and miss newly modified files and test durations. Our objective is a zero-server, language-neutral framework that keeps failure probability, change relevance, and execution cost strictly modular so we can prove empirically what each signal contributes."

---

### Slide 3 — Dataset & Leakage-Free Experimental Harness
- **Visual / Layout:** Gate 1 summary table (`okhttp`, `cloudify`, `titan`, `HikariCP`) + 60/10/30 chronological build-boundary split diagram (`train -> validation -> test`, never shuffled, `build_seq < b`).
- **Key Points:**
  - **RTPTorrent v1.0** (`okhttp`: 5,497 jobs / 215 test failing; `cloudify`: 4,973 / 149; `titan`: 941 / 76; `HikariCP`: 1,577 / 32 used for dev after failing median $\ge 20$ classes).
  - Build inference (`MAX_SIBLING_GAP = 10`) achieved **0 split Travis builds** in Gate 1.
  - **Anti-leakage invariant:** `order()` sees only `PRE_RUN_JOB_COLUMNS`; `observe()` runs strictly after all sibling jobs in build $b$ are scored (`tests/test_no_leakage.py`).
- **Speaker Notes (40s):**
  > "We evaluate on three RTPTorrent v1.0 projects that passed all Gate 1 checks—`okhttp`, `cloudify`, and `titan`—keeping `HikariCP` as a fast development benchmark. Because sibling jobs of one CI build run concurrently, our harness groups them into inferred builds with zero split builds and enforces `build_seq < b` strictly: a job never sees its own verdict, a sibling job's outcome, or future commits. Automated leakage tests enforce this across every signal."

---

### Slide 4 — Three-Layer System Architecture
- **Visual / Layout:** Layered dependency diagram (`integrations -> ingest -> core`, unidirectional arrows) with `tests/test_layers.py` AST guard badge.
- **Key Points:**
  - `core/`: language- and dataset-neutral (`schema.py`, `signals/`, `models/`, `fusion/`, `explain/`, `eval/`).
  - `ingest/`: RTPTorrent v1.0 reader, `git diff --numstat -M`, point-in-time `change_context.py`.
  - `integrations/`: `tcp rank --build <id>` CLI (and future GitHub Action / runner adapters).
- **Speaker Notes (30s):**
  > "To keep the research core reusable as an open-source CI tool, we split the codebase into three strict layers: `integrations` depends on `ingest`, and both depend on `core`, never upwards. `core` never touches Git subprocesses or RTPTorrent CSVs, which is verified automatically by an AST import guard in `test_layers.py`."

---

### Slide 5 — Modular Signals: $P$, $R$, and $C$
- **Visual / Layout:** Three-column signal cards with analogy callout: *"A mechanic checks parts near the repair ($R$) and parts that broke before ($P$), doing quick checks first ($C$)."*
- **Key Points:**
  - **$P$ (Failure Probability):** 15 `HISTORY_FEATURES` + expanding-window XGBoost retrained every 50 jobs (`scale_pos_weight`; an uncalibrated risk score), `ewma_fast` ($\alpha=0.8$) cold-start fallback.
  - **$R$ (Language-Neutral Change Relevance):** Incremental `co_change` & `co_failure` (zero-prior shrinkage $k=2.0$), point-in-time `blob_sha`-deduplicated Okapi BM25 (zero-overlap guard), `path_sim`; Java naming rules off by default.
  - **$C$ (Execution Cost):** Online Welford mean/variance + `median_last_5_s`, corrupt-duration clamping, job-median fallback.
- **Speaker Notes (45s):**
  > "Think of the three signals like a mechanic: check what broke before ($P$), check parts near today's repair ($R$), and run quick checks before slow ones ($C$). $P$ uses XGBoost over 15 historical features with a recency fallback. $R$ is completely language-neutral—combining co-change, point-in-time BM25 deduplicated by Git `blob_sha`, co-failure with zero-prior shrinkage, and path overlap. $C$ tracks a 5-run median duration via Welford's online algorithm."

---

### Slide 6 — Explainable Log-Linear Fusion & Validation-Only Tuning
- **Visual / Layout:** Central formula box + two-stage validation tuning pipeline (`train + validation -> grid search on APFDc -> lock weights -> single test evaluation`).
- **Key Points:**
  - Formula: $\text{score}(t) = \alpha \log P(t) + \beta \log(\varepsilon + R(t)) - \gamma \log C(t)$ (`NaN`-before-clipping guards, `np.lexsort` deterministic tie-breaking).
  - Ablation arms (`P`, `P+R`, `P+C`, `P+R+C`) execute through the same `FusionRanker` by zeroing disabled weights.
  - Validation-only tuning ($\alpha=1.0$, $\beta,\gamma \in [0.01, 4.0]$, $\varepsilon \in [10^{-4}, 10^{-2}]$) maximizes validation `APFDc` without touching the test split.
  - `FusionBreakdown` retains `(p_term, r_term, c_term)` for one-line explanations.
- **Speaker Notes (35s):**
  > "Instead of a black-box ranker, we fuse $P$, $R$, and $C$ with an explainable log-linear formula, sanitizing non-finite values before clipping so scores are always finite. Disabled signals simply set their weight to zero, keeping ablations exact. Weights are grid-searched strictly on the 10% validation window using duration-weighted `APFDc`, and every test's score retains its per-signal breakdown."

---

### Slide 7 — E1 Baselines & E2 Signal Ablation
- **Visual / Layout:** Embed [e2_ablation.png](file:///Users/sashwath/Projects/College%20Project/tcp/report/figures/e2_ablation.png) + compact callout table of `p_r` vs. `p_r_naming` (`≤ 0.11 pp` on the main projects, `≤ 0.23 pp` overall).
- **Key Points:**
  - **E1 (Gate 2):** `p_only` beats `random` ($p \le 5.4 \times 10^{-10}$, $A_{12} \in [0.83, 0.98]$), but only matches `recently_failed`—motivating $R$ and $C$.
  - **E2 (Gate 3):**
    - `cloudify`: `p_r` / `p_r_c` lift APFD to **`97.44%`** / **`97.40%`** ($+2.97\text{ pp}$, $p = 3.17 \times 10^{-5}$, Holm $p_{\text{adj}} = 1.65 \times 10^{-3}$), the only gains that survive Holm correction across 54 headline tests. APFDc rises to **`93.06%`** (raw $p = 6.15 \times 10^{-3}$, not significant after correction).
    - `okhttp`: `p_r` reaches the highest APFD (**`94.93%`**); `p_r_c` gives the highest APFDc (**`88.67%`**) and lowest TTFF (**`20.0 s`**), neither significant ($p = 0.102$ for APFDc), while APFD falls `1.82 pp` (significant after Holm).
    - **Optional Java naming rules:** fire on only `0.34–1.81%` of runs (`0/164` failing runs on `titan`, `1/219` on `okhttp`, `8/159` on `cloudify`), so adding them changes APFD/APFDc by `≤ 0.23 pp` (`≤ 0.11 pp` on the main projects).
    - **Statistics:** 5 of 54 headline comparisons survive Holm correction; after correction, no arm significantly beats `recently_failed` on any main project.
- **Speaker Notes (45s):**
  > "In E1, $P$ alone clearly beat random ordering, yet only tied the `recently_failed` baseline. In E2, the clearest effect of $R$ is on `cloudify`: adding $R$ lifts APFD by nearly 3 percentage points to 97.44%, and that gain survives Holm correction across 54 headline tests. On `okhttp`, adding $R$ and $C$ gives the highest APFDc, 88.67%, and the lowest TTFF, 20 seconds, but those gains are not statistically significant and APFD drops. The hatched bars show that Java naming rules barely fire on this dataset, so adding them changes the results by at most 0.23 percentage points."

---

### Slide 8 — E4 Time-Budget Recall & E6 Cross-Project Generalization
- **Visual / Layout:** Embed [e4_budget.png](file:///Users/sashwath/Projects/College%20Project/tcp/report/figures/e4_budget.png) + E6 macro-average callout box.
- **Key Points:**
  - **E4 Tight Budgets:** On `cloudify`, `p_r_c` catches **`74.2%`** of failures in just `10%` of suite time (`0.0%` for `original`) and **`89.3%`** in `25%`; on `okhttp`, **`89.8%`** at `25%` (`87.3%` AUC).
  - **E6 Cross-Project Macro Averages (`okhttp`, `cloudify`, `titan`):**
    - `p_r`: **Highest macro APFD (`90.04%`, avg rank `2.33`)**.
    - `p_r_c`: **Highest non-oracle macro APFDc (`84.22%`, avg rank `3.00`)**, on par with `recently_failed` (`84.18%`), and **lowest macro TTFF (`170.1 s`** vs. `243.3 s` `recently_failed` and `826.6 s` `original`; the TTFF lead comes mainly from `titan`).
- **Speaker Notes (35s):**
  > "When CI teams impose strict time caps, `P+R+C` captures 74% of failures within 10% of suite time on `cloudify` and nearly 90% within 25% of suite time on `okhttp`. Across the three benchmark projects, `p_r` ranks first on macro APFD at 90.04%. Full `p_r_c` matches `recently_failed` on macro APFDc, 84.22% against 84.18%, and cuts average time to first failure from 826.6 seconds under the original order to 170.1 seconds, mostly on `titan`."

---

### Slide 9 — E7 CI Time, Runner Cost & $\text{CO}_2$ Savings
- **Visual / Layout:** Embed [e7_cost.png](file:///Users/sashwath/Projects/College%20Project/tcp/report/figures/e7_cost.png) + summary metric callout (`2,687.8 net min` saved vs. `1.68 min` total overhead).
- **Key Points:**
  - Charges per-job inference (`1.09–6.41 ms/job` for `p_r_c`) + measured XGBoost retraining (`0.15–0.73 s/fit` every 50 jobs) across **all `6,006` test-split jobs** (`440` failing).
  - `p_r_c` nets **`2,687.8` runner-minutes (~44.8 hours)** over `original` (`$21.50–$86.01`, `0.1344–1.9352 kg CO2e`) and **`+284.3` gross minutes** over `recently_failed`.
  - Total ML overhead across all `6,006` jobs is **`1.68 min`**; break-even failure rates are **`0.0002%–0.046%`** (vs. observed `5.90%–18.45%`).
  - **Attribution:** `p_only` alone nets `2,669.9` min (`99.3%`); the non-ML `recently_failed` heuristic nets `2,405.1` min; `titan` contributes `87%` of the total and `272.8` of the `+284.3` min over `recently_failed`, a per-job TTFF difference that is not significant ($p = 0.73$). Savings assume fail-fast CI; overhead covers scoring + retraining only.
- **Speaker Notes (40s):**
  > "For E7, we charged ranker overhead to every test-split job, all 6,006 passing and failing jobs, combining measured scoring latency with benchmarked XGBoost retraining time. Total overhead was 1.68 minutes, against 2,687.8 net runner-minutes saved over the original CI order. Almost all of that comes from the failure-history signal: $P$ alone saves 2,669.9 minutes, and even the simple recently-failed heuristic saves 2,405. Most of it is on `titan`, whose suites run for tens of minutes. These numbers assume CI stops at the first failure, and the overhead excludes Git preprocessing, so the break-even fail rate of under 0.05% is a lower bound."

---

### Slide 10 — Live CLI Explainability Case Study
- **Visual / Layout:** Terminal output screenshot/code block of `tcp rank --project HikariCP --build 72150503 --top 5` highlighting Rank 1 (`TestValidation`).
- **Key Points:**
  - Command: `tcp rank --project HikariCP --build 72150503 --top 5` (`build_seq 1489`, tuned weights $\alpha=1.0, \beta=2.0, \gamma=1.0, \varepsilon=0.01$).
  - `com.zaxxer.hikari.TestValidation` (the actual failing test, originally at index 9) is promoted to **Rank 1** with risk score `0.069` (CLI reason: `6.9% fail risk, test file changed, 0.04 s`; the CLI prints the uncalibrated $P$ score as a percentage).
  - Build `72150503` (`build_seq 1489`) is a genuine test-split offender job (`is_offender = True`), unused in training or tuning. Ranks 2–5 share `path overlap (0.50–0.60)` because every `HikariCP` path shares the `com/zaxxer/hikari` package tokens.
  - Also supports `--job` filtering and `--json` output for CI pipeline integration.
- **Speaker Notes (30s):**
  > "To make rankings trustworthy for developers, `tcp rank` explains every position in one line. On `HikariCP` build `72150503`, the failing test `TestValidation` originally sat at position 10. Our ranker promotes it straight to Rank 1 and tells the developer why: a risk score of 0.069 (printed as 6.9%, but uncalibrated, so not a probability), the test file itself changed in this commit, and it runs in 0.04 seconds."

---

### Slide 11 — UN SDG Alignment & Threats to Validity
- **Visual / Layout:** Two-column layout: Left = SDG 9 / 12 / 13 icons & quantified metrics; Right = Internal / External / Construct threats.
- **Key Points:**
  - **SDG 9:** Zero-server, language-neutral CI infrastructure (`integrations -> ingest -> core`).
  - **SDG 12:** `2,687.8` net runner-minutes saved at `1.68 min` overhead (`0.0002%–0.046%` break-even fail rate).
  - **SDG 13:** `0.1344–1.9352 kg CO₂e` net carbon reduction across `low/mid/high` grid scenarios.
  - **Threats:** (i) fail-fast sequential execution assumed: under Maven Surefire's default full-suite run, runner savings are zero and only feedback latency improves; (ii) split cuts placed using failure counts (`split_by="eligible"`); (iii) E7 overhead covers scoring + retraining only (Git/BM25 preprocessing untimed); (iv) 54 headline hypotheses, only 5 survive Holm; (v) `titan` dominates aggregate TTFF and `87%` of E7 savings; (vi) validation ties resolved to minimum weights (`0.01`), no zero option, `24` validation jobs on `titan`; (vii) $P$ is an uncalibrated risk score. Also: order-independence and single-run flakiness in replay; Java/Maven class-level dataset; modeled power/pricing/grid ranges.
- **Speaker Notes (35s):**
  > "Our work aligns with SDG 9 through open-source, language-neutral build infrastructure, SDG 12 through reducing wasted CI compute, and SDG 13 through quantified carbon savings. The main threats: the savings assume CI stops at the first failure, which Maven does not do by default; split cut points were placed using failure counts; the overhead excludes Git preprocessing; only 5 of 54 headline tests survive multiple-comparison correction; `titan` dominates the totals; validation ties pick the smallest weights on small windows; and $P$ is a risk score, not a calibrated probability. Replay also assumes order-independent tests, and the dataset is Java/Maven at class granularity."

---

### Slide 12 — Conclusion & Future Roadmap
- **Visual / Layout:** Summary checklist (Phases 1–4 locked, 142 tests passing, E1–E7 verified) + 2-stage post-thesis roadmap (`v0.1` GitHub Action/CLI -> `v0.3` Adaptive Conformal Selection).
- **Key Points:**
  - History-based prioritization ($P$) delivers large gains over the original CI order; adding $R$ and $C$ reaches parity with `recently_failed` (macro APFDc `84.22%` vs. `84.18%`) and a Holm-significant APFD gain on `cloudify`, with `1.68 min` of measured model overhead.
  - **Future Work:**
    1. **Safe Test Selection (E7a/E7b):** Adaptive Conformal Inference to skip low-risk tests under bounded miss rates (e.g., $\alpha=5\%$) with $\varepsilon$-exploration.
    2. **Open-Source Release:** JUnit XML reader, SQLite CI-cache store, `pytest`/`Jest`/JUnit 5 adapters, and GitHub Action.
- **Speaker Notes (30s):**
  > "In conclusion, keeping $P$, $R$, and $C$ modular and leakage-free let us measure what each signal adds: failure history does most of the work, change relevance gives a significant gain on `cloudify`, and cost trades APFD for faster first failures. Next, we plan to extend the locked `core` engine with Adaptive Conformal Inference for safe test skipping and ship an open-source GitHub Action and runner plugins. Thank you—I'm happy to take questions."

---

### Anticipated Viva Q&A

1. **Q: In E1, why did your XGBoost `p_only` model only match `recently_failed` instead of beating it cleanly?**
   - **A:** `recently_failed` (`ewma_fast` with $\alpha=0.8$) is already one of the 15 features inside `TestHistory`, and verdict history alone carries limited extra signal beyond recent failures (`Gate 2` finding). $P$ also cannot see which files today's commit changed or how long a test takes, which is what E2 tests. The evidence that survives scrutiny is `cloudify`: adding $R$ lifts APFD by `+2.97 pp` (`94.47%` $\rightarrow$ `97.44%`, 32 wins vs. 11 losses), significant after Holm correction over 54 headline tests ($p_{\text{adj}} = 1.65 \times 10^{-3}$), and recall within `10%` of suite time rises to `74.2%` (vs. `71.8%` for `p_only` and `72.5%` for `recently_failed`). On `okhttp`, `p_r_c` has the highest recall within `25%` and `50%` of suite time (`89.8%` / `95.8%` vs. `88.4%` / `94.9%` for `p_only` and `88.1%` / `93.0%` for `recently_failed`), though these recall differences were not tested for significance. Across the three main projects, the full model is on par with `recently_failed` (`84.22%` vs. `84.18%` macro APFDc), not ahead of it.
2. **Q: Why did `titan` pin $\beta$ and $\gamma$ to the lower grid boundary (`0.01`) during validation tuning?**
   - **A:** Three reasons. (1) The validation window is small: `24` eligible jobs. (2) The tuned `p_r` and `p_r_c` reached validation APFDc of only `0.7424` and `0.7427`; the grid has no `0`, so the tuner could not switch $R$ or $C$ off, and validation ties are resolved toward the smallest $\beta$, $\gamma$, and $\varepsilon$, so a flat landscape lands on `0.01`. (3) Equal-weight averaging diluted $R$: each single $R$ component scored higher on `titan` validation (`0.7434–0.7493`) than the four-component mean. We did not re-tune on the test split. On test, `p_r_c` lowers mean TTFF versus `recently_failed` by `215.4 s`, but the per-job difference is not significant ($p = 0.73$), and `recently_failed` keeps higher APFD/APFDc on `titan`. The fixes are future work: include `0` in the grid, save the full grid, and tune per-component $R$ weights.
3. **Q: Does matching the Java naming rules prove that $R$ works in any language?**
   - **A:** No. The naming rules fire on only `0.34–1.81%` of test-split runs (`0/164` failing runs on `titan`, `1/219` on `okhttp`, `8/159` on `cloudify`), so adding them changes APFD/APFDc by at most `0.23 pp` (`≤ 0.11 pp` on the main projects). This shows the language-neutral components do not depend on naming rules in these Java projects. The tokenizer and BM25 contain no Java-specific logic, but the RTPTorrent adapter maps Java class names to `.java` files, and testing on Python or JavaScript repositories is future work.

---

## Part 2 — 3-Minute Recorded / Live Demo Script (`0:00–3:00`)

**Setup before recording:**
- Terminal open in `/Users/sashwath/Projects/College Project/tcp` with `.venv` activated (`source .venv/bin/activate`).
- Viewer tab/window ready with `results/e2_ablation.md`, `results/e7_cost.md`, and `report/figures/{e2_ablation,e4_budget,e7_cost}.png`.

### `0:00 – 0:35` | Architecture & Test Suite Verification
- **On screen:** Show `src/tcp/` layout and run `pytest -q` (or `make test`).
  ```bash
  ls src/tcp/core src/tcp/ingest src/tcp/integrations
  python -m pytest -q
  ```
- **Narration:**
  > "This is my cost-aware, change-aware test prioritization project. The codebase enforces a strict three-layer architecture—`integrations` into `ingest` into `core`—so the prioritization core stays completely language- and dataset-neutral. Running `pytest` executes all 142 unit tests, including automated AST layer guards in `test_layers.py` and build-level anti-leakage checks in `test_no_leakage.py` across all three signals."

### `0:35 – 1:50` | Live Explainable Ranking Demo (`HikariCP` Build `72150503`)
- **On screen:** Run `tcp rank` in human-readable mode and JSON mode:
  ```bash
  tcp rank --project HikariCP --build 72150503 --top 5
  tcp rank --project HikariCP --build 72150503 --top 3 --json
  ```
- **Expected Key Output:**
  ```text
  Project: HikariCP | build 72150503 (build_seq 1489) | weights (tuned): alpha=1.0 beta=2.0 gamma=1.0 eps=0.01

  Job 72150503 | commit 0dbdc47f | 21 tests | 6 changed files
    rank |   score | test_id                              | reason
    -----+---------+--------------------------------------+-----------------------------------------
       1 |  -0.096 | com.zaxxer.hikari.TestValidation     | 6.9% fail risk, test file changed, 0.04 s
  ```
- **Narration:**
  > "Let's rank a real failing CI build from `HikariCP`—build `72150503`. The CLI replays only builds strictly before `build_seq 1489`, loads the project's validation-tuned weights, and prints each ranked test with a one-line explanation. Notice `TestValidation` at Rank 1: in the original CI order it ran 10th and was the exact test that failed. Our ranker promoted it to Rank 1 because it had a risk score of 0.069 (the CLI prints it as 6.9% fail risk, but it is an uncalibrated score), the test file itself changed in this commit, and it executes in 0.04 seconds. Passing `--json` outputs the full per-signal log-term breakdown for CI/CD integration."

### `1:50 – 2:35` | Reproducibility & Experimental Artifacts (`E1–E7`)
- **On screen:** Show `Makefile` (`reproduce` target) and flip briefly through `report/figures/e2_ablation.png`, `e4_budget.png`, and `e7_cost.png`.
  ```bash
  grep -A 12 "^experiments:" Makefile
  ```
- **Narration:**
  > "Every number in the thesis is reproducible end-to-end via `make reproduce`, which runs E1 through E7 and generates all publication figures from CSVs. In `e2_ablation.png`, `P+R` lifts `cloudify` APFD to 97.44%, `P+R+C` leads `okhttp` APFDc at 88.67%, and adding Java naming rules changes the results by at most 0.23 percentage points because those rules rarely fire on this dataset. In `e4_budget.png`, we capture 74% of `cloudify` failures in just 10% of suite time and 90% of `okhttp` failures in 25%."

### `2:35 – 3:00` | Cost, $\text{CO}_2$ Impact & Wrap-Up
- **On screen:** Show `report/figures/e7_cost.png` and `results/e7_cost.md`.
- **Narration:**
  > "Finally, in `e7_cost.png`, even after subtracting inference latency and amortized XGBoost retraining across all 6,006 passing and failing test-split jobs—just 1.68 minutes of total overhead—`P+R+C` nets 2,687.8 runner-minutes saved under fail-fast CI (99.3% of it already achieved by $P$ alone, mostly on `titan`), \$21.50 to \$86.01 in runner spend, and up to 1.94 kilograms of $\text{CO}_2$ equivalent, with break-even failure rates below 0.05%. Thank you."
