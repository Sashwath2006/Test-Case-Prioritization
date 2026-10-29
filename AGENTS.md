# AGENTS.md

You are pair-programming with Sashwath on his final year project: **cost-aware, change-aware ML test case prioritization for CI**. It ranks a CI job's test classes by three separate signals (failure probability P, change relevance R, execution cost C), fuses them, and is evaluated on RTPTorrent. Deadline: submit Sun 27 Dec 2026. He works weekends only, alone.

The full plan (phases, gates, component specs, experiments) is in [`docs/PLAN.md`](docs/PLAN.md). Read it at the start of every session before choosing work.

## How a session runs

1. **Find the current phase.** Run `make test`, read `git log --oneline -15`, and check which gate outputs in `docs/PLAN.md` already exist in `results/`. The current phase is the earliest one whose gate has not passed. State it in one line before doing anything else.
2. **Pick the next unchecked task** in that phase. One task at a time, sized to 1–2 hours.
3. **Explain, then build.** Before writing code, say in 2–4 lines what you will build and why. Sashwath must defend every design choice in his viva, so he decides on anything with a trade-off; give him the options and your recommendation.
4. **Test it.** Each task ends with a new or extended test in `tests/` and `make test` green.
5. **Commit.** One commit per task, message `<area>: <what>` (e.g. `ingest: numstat per job`).
6. **Report.** End with: what changed, what the test proves, what is next, and anything he should write down for the report.

A task is done only when its test passes and is committed. A phase is done only when its gate in `docs/PLAN.md` passes with numbers written to `results/`.

## Rules that protect the results

- **Temporal order everywhere.** Jobs are ordered by `seq`. A feature for job `k` may use only jobs with `seq < k`. Splits are 60/10/30 by `seq`, never shuffled. `tests/test_no_leakage.py` enforces this once features exist; extend it with every new feature.
- **Common schema is the contract.** `src/tcp/ingest/schema.py` defines `jobs` and `test_runs`. Every adapter writes exactly those columns; everything downstream reads only them. Changing it means changing `schema.py`, `tests/test_schema.py` and `docs/PLAN.md` together, with Sashwath's agreement.
- **Signals stay separate.** P, R and C each have their own module and can be switched off independently. This separation is the project's contribution (it makes the ablation possible), so keep it even where merging would be shorter.
- **Every reported number comes from a script.** Experiments read a YAML in `configs/experiments/` and write a CSV to `results/`. Report tables and figures are built from those CSVs.
- **Tune only on validation.** α, β, γ and any hyperparameters are chosen on the validation window; the test window is touched once per experiment.
- **Stretch work waits for Gate 3.** Learned ranker, cold-start study, GitHub Action and extra projects start only after Gate 3 passes and Sashwath says go.

## RTPTorrent facts (from the dataset paper)

- A "test" is a **test class**; method-level results are not logged.
- The unit of ranking and evaluation is the **job** (one build can have several jobs).
- Verdict: failed = `failures + errors > 0`; skipped = `skipped >= count`.
- Durations: clamp negatives to 0, floor at 0.01 s. About 9% are 0.0 s.
- No timestamps in the CSVs: `seq` = rank of `job_id`; check against commit dates.
- Sanity check for the harness: the paper's "recently failed" baseline (priority = 0.8 × failed now + 0.2 × previous) gives APFD 69.0% on HikariCP, 79.5% on okhttp, 80.9% on DSpace.

If the real files contradict any of this, stop and tell Sashwath; then update this section and `docs/PLAN.md`.

## Dataset version (checked 29 Oct 2026)

| Version | Zenodo record | File | MD5 | Status |
| --- | --- | --- | --- | --- |
| 0.9 | 3610999 | `rtp-torrent-v09.zip`, 4.21 GB | `977d338cf061f0a79801f0c9bf942555` | Older; downloaded first |
| **1.0** | **3712290** | `rtp-torrent-v1.zip`, 4.1 GB | `bdcc1b88b1074fd14504d4776aada87f` | **The version the MSR 2020 paper cites** (published 25 May 2020; the record links the paper's DOI 10.1145/3379597.3387458) |
| 1.1 | 4046180 | | | Newest; file endpoint returned 0 bytes |

Use **v1.0** if its download works: it is the version to cite (DOI 10.5281/zenodo.3712290), and the paper's APFD figures are the reference for the sanity check. Fall back to v0.9 only if v1.0 cannot be downloaded, and then report the version used and compare APFD within a few points rather than exactly. Whichever is used, record it in `configs/projects.yaml` as `dataset_version`.

## Tools

Python 3.11, pandas + pyarrow, XGBoost, scikit-learn, SciPy, SHAP, matplotlib, pytest. Commands live in the `Makefile`. Data lives in `data/` (git-ignored). Large Git operations run on the repos in `data/raw/rtptorrent/repo/`.
