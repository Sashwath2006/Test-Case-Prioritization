# AGENTS.md

You are pair-programming with Sashwath on his final year project: **cost-aware, change-aware ML test case prioritization for CI**. It ranks a CI job's test classes by three separate signals (failure probability P, change relevance R, execution cost C), fuses them, and is evaluated on RTPTorrent. Phases, gates and dates are in `docs/PLAN.md`.

The plan (scope, phases, gates, experiments) is in [`docs/PLAN.md`](docs/PLAN.md). Background, current status, decisions and open questions are in [`docs/CONTEXT.md`](docs/CONTEXT.md). Read both at the start of every session before choosing work, and update the Status and Decisions sections of `docs/CONTEXT.md` at the end. Code layout and design decisions are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): read it before adding or moving a module. [`docs/PRODUCT.md`](docs/PRODUCT.md) is the post-thesis plan; no product work before the thesis is submitted. If `notes/PRIVATE.md` exists, read it too: it is git-ignored and holds the personal schedule and open questions, so never copy its contents into tracked files.

## How a session runs

1. **Find the current phase.** Run `make test`, read `git log --oneline -15`, and check which gate outputs in `docs/PLAN.md` already exist in `results/`. The current phase is the earliest one whose gate has not passed. State it in one line before doing anything else.
2. **Pick the next unchecked task** in that phase. One task at a time, sized to 1–2 hours.
3. **Explain, then build.** Before writing code, say in 2–4 lines what you will build and why. Sashwath must defend every design choice in his viva, so he decides on anything with a trade-off; give him the options and your recommendation.
4. **Test it.** Each task ends with a new or extended test in `tests/`, `make format` run, and `make lint test` green.
5. **Commit.** One commit per task, message `<area>: <what>` (e.g. `ingest: numstat per job`).
6. **Report.** End with: what changed, what the test proves, what is next, and anything he should write down for the report.

A task is done only when its test passes and is committed. A phase is done only when its gate in `docs/PLAN.md` passes with numbers written to `results/`.

## Rules that protect the results

- **Temporal order everywhere, counted in builds.** Jobs of one build run at the same time, so a feature for a job in build `b` may use only jobs with `build_seq < b` (never its sibling jobs). Splits are 60/10/30 in `build_seq` order, cut only between builds and counted in eligible failing jobs (decided 8 Dec), never shuffled. `tests/test_no_leakage.py` enforces this once features exist; extend it with every new feature.
- **Layers point one way.** `src/tcp/core/` (signals, models, fusion, policy, explain, eval) imports nothing from `tcp.ingest` or `tcp.integrations`; `ingest` may import `core`; `integrations` may import both. `tests/test_layers.py` enforces this. Dataset-specific code (RTPTorrent) lives in `ingest/` and `experiments/`, never in `core/`.
- **Common schema is the contract.** `src/tcp/core/schema.py` defines `jobs` and `test_runs`. Every adapter writes exactly those columns; everything downstream reads only them. Changing it means changing `schema.py`, `tests/test_schema.py` and `docs/PLAN.md` together, with Sashwath's agreement.
- **Signals stay separate.** P, R and C each have their own module and can be switched off independently. This separation is the project's contribution (it makes the ablation possible), so keep it even where merging would be shorter.
- **Every reported number comes from a script.** Experiments read a YAML in `configs/experiments/` and write a CSV to `results/`. Report tables and figures are built from those CSVs.
- **Tune only on validation.** α, β, γ and any hyperparameters are chosen on the validation window; the test window is touched once per experiment.
- **The cost report waits for Gate 3.** E7 (fail-fast savings, money and CO₂ conversion, overhead timing) starts only after Gate 3 passes and Sashwath says go. Safe selection with ACI (E7a) and exploration (E7b) are stretch: only if ahead after Gate 4. The learned ranker (E3), cold-start study (E5), GitHub Action and pytest plugin demo were cut in the 8 Dec re-plan; the third results project came back once the real data showed titan qualifies (see `docs/CONTEXT.md`).
- **R stays language-neutral.** Relevance is built from co-change, BM25 and co-failure; Java name rules are only an optional extra, so the same code works on any repository later.

## RTPTorrent facts

Checked against the v1.0 files on 8 Dec 2026.

- **Layout.** `scripts/extract_rtptorrent.py` unpacks what we use into `data/raw/rtptorrent/`: `<user>@<project>/` (test CSV, `-patches.csv`, `-offenders.csv`, `-pr.csv`, `baseline/`), `repo/<user>@<project>/` (bare Git repositories) and the shared `tr_all_built_commits.csv`. Code names projects by their short name (`okhttp`).
- A "test" is a **test class**; method-level results are not logged. The unit of ranking and evaluation is the **job**.
- **Builds.** Jobs of one build run concurrently and build the same commits; Travis numbers them build id + 1, + 2, .... The archive gives build ids only for failing jobs (in `baseline/`), so `infer_builds` groups jobs whose ids are at most 10 apart and that built exactly the same commits. Checked against the real ids (join report): no Travis build is ever split, which is what matters for leakage; a few are merged (a push build and a pull-request build of the same commits, started moments apart), which only hides a little history.
- **Commits.** `tr_all_built_commits.csv` maps jobs to commits n:m: a push can build several commits. `changed_files` is the union of their files from `-patches.csv`; `commit_sha` is the newest of them according to Git. Jobs without any commit are dropped (about 44% of okhttp's jobs, a few percent elsewhere).
- Verdict: failed = `failures + errors > 0`; skipped = `skipped >= count`. Durations: clamp negatives to 0, floor at 0.01 s; 4–9% of rows are 0.0 s.
- No timestamps in the CSVs: `seq` = rank of `job_id`, `build_seq` = rank of the build; the join report checks a sample against commit dates.
- `-offenders.csv` lists jobs that broke a run of green builds (new regressions); `-pr.csv` lists pull-request jobs. Both become flags on `jobs`.
- `baseline/<project>@<strategy>.csv` holds the published orders (untreated, recently-failed with alpha 0.8, random, optimal-failure, optimal-failure-duration, matrix-naive, matrix-conditional-prob) for exactly the failing jobs that have commits; `index` is the position in the order. Use them to check metrics and harness and as two extra literature baselines (the matrix strategies). The ceiling comes from the harness (`optimal_order`).
- The published recently-failed orders use **only failing jobs** as history (and, per the paper, skip builds still running). Our `RecentlyFailed` uses every earlier build, which is what a real CI would have.
- Harness check (`results/e1_baselines.md`, 8 Dec): our CI order and optimal order give the same APFD as the published `untreated` and `optimal-failure` orders on every failing job; our recently-failed ranker, given the published history rule, matches the published APFD on 81–93% of jobs. The paper's Table 3 figures do **not** reproduce on v1.0 (published recently-failed orders: okhttp 91.7% vs the paper's 79.5%, cloudify 91.8 vs 91.2, titan 78.5 vs 75.0, HikariCP 71.0 vs 69.0; CI order 2–4 points off). Don't chase the paper's numbers.
- Failures cluster early in each project's history. Counting the 60/10/30 cuts in builds left only 69 (okhttp), 31 (cloudify) and 36 (titan) eligible jobs in the test window, so the cuts are counted in eligible jobs (`split_by="eligible"`, the harness default): 215, 149 and 76 test jobs, 72, 49 and 24 validation jobs.

If the real files contradict any of this, stop and tell Sashwath; then update this section and `docs/PLAN.md`.

## Dataset version (checked 29 Oct 2026)

| Version | Zenodo record | File | MD5 | Status |
| --- | --- | --- | --- | --- |
| 0.9 | 3610999 | `rtp-torrent-v09.zip`, 4.21 GB | `977d338cf061f0a79801f0c9bf942555` | Older; downloaded first |
| **1.0** | **3712290** | `rtp-torrent-v1.zip`, 4.1 GB | `bdcc1b88b1074fd14504d4776aada87f` | **The version the MSR 2020 paper cites** (published 25 May 2020; the record links the paper's DOI 10.1145/3379597.3387458) |
| 1.1 | 4046180 | | | Newest; file endpoint returned 0 bytes |

Use **v1.0** if its download works: it is the version to cite (DOI 10.5281/zenodo.3712290). The paper's APFD figures were meant as the sanity-check reference, but on 8 Dec they turned out not to reproduce on v1.0, so the harness is checked against the published `baseline/` orders instead (see above). Fall back to v0.9 only if v1.0 cannot be downloaded, and then report the version used and compare APFD within a few points rather than exactly. Whichever is used, record it in `configs/projects.yaml` as `dataset_version`.

## Tools

Python 3.11, pandas + pyarrow, XGBoost, scikit-learn, SciPy, SHAP, matplotlib, pytest, ruff (lint and format, configured in `pyproject.toml`, line length 110). Commands live in the `Makefile`; `make help` lists them. Data lives in `data/` (git-ignored). Large Git operations run on the repos in `data/raw/rtptorrent/repo/`.
