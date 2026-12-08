# Phase 1 join report

## Gate 1

| Criterion | Bar | HikariCP | okhttp | cloudify | titan |
| --- | --- | --- | --- | --- | --- |
| commits found in repo | >= 95% | 100.0% pass | 99.7% pass | 100.0% pass | 100.0% pass |
| jobs with changed files | >= 70% | 98.9% pass | 93.7% pass | 99.1% pass | 99.5% pass |
| failing jobs | >= 100 | 125 pass | 779 pass | 496 pass | 254 pass |
| median test classes per job | >= 20 | 14 **FAIL** | 47 pass | 49 pass | 38 pass |
| durations > 0 s (raw CSV) | >= 80% | 95.5% pass | 91.6% pass | 95.9% pass | 96.3% pass |
| duration spread p90/p10 | > 5 | 88.8x pass | 661.0x pass | 228.2x pass | 469.2x pass |
| sampled jobs in commit-date order | >= 90% | 100.0% pass | 98.0% pass | 100.0% pass | 100.0% pass |
| Travis builds split by the inference | <= 0 | 0 pass | 0 pass | 0 pass | 0 pass |
| **Gate 1** | all | **fail** | **pass** | **pass** | **pass** |

## Context

| | HikariCP | okhttp | cloudify | titan |
| --- | --- | --- | --- | --- |
| jobs in the test CSV | 1,662 | 9,772 | 5,206 | 1,075 |
| jobs kept (have a commit) | 1,577 | 5,497 | 4,973 | 941 |
| share kept | 94.9% | 56.3% | 95.5% | 87.5% |
| builds (inferred) | 1,518 | 3,043 | 4,971 | 384 |
| jobs per build | 1.0 | 1.8 | 1.0 | 2.5 |
| inferred builds matching Travis build ids | 98.4% | 88.1% | 100.0% | 100.0% |
| Travis builds merged (same commits, moments apart; harmless) | 1 | 43 | 0 | 0 |
| test runs above the 0.01 s floor | 86.7% | 70.9% | 78.5% | 91.2% |
| failing jobs that are offenders | 52 | 386 | 373 | 100 |
| pull-request jobs | 2 | 186 | 5 | 23 |

## Notes

- Jobs without any commit in tr_all_built_commits.csv are dropped before every count except the first context row.
- Commit-date order is checked on 50 jobs sampled with seed 0, compared in seq order.
- Inferred builds are compared with Travis build ids, which the baseline files give for failing jobs only. A split build would let a job learn from a sibling running at the same time; a merged build only hides some history.
- Median test classes counts distinct classes per job (a class logged twice in one job counts once).
