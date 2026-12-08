"""Temporal replay (Phase 2): run a ranker over a project's history in build order and score it.

The replay walks the builds in `build_seq` order. For every eligible job of a build in the target split
it asks the ranker for an order, then scores that order with the job's real verdicts and durations.
Only after the whole build is scored does the ranker see the build's results (`observe`). So a ranker
cannot use a job's own outcome, or a sibling job's, when it orders a job: the build-level leakage rule
of AGENTS.md holds by construction.

What a ranker sees when it orders a job is limited to what is known before the tests run:
PRE_RUN_JOB_COLUMNS of the job and PRE_RUN_TEST_COLUMNS of its tests (no verdicts, no durations of
this run, no offender flag).

Splits are 60/10/30 in time order, cut only between builds and never shuffled. By default the cuts are
counted in eligible jobs (decided 8 Dec: failures cluster early, so counting builds left too few failing
jobs to test and tune on). Eligible jobs have at least one failing test and at least MIN_TESTS tests, as
in the TCPFramework study on RTPTorrent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import pandas as pd

from tcp.core.eval.metrics import DEFAULT_BUDGETS, optimal_order, order_metrics

SPLITS: tuple[str, ...] = ("train", "validation", "test")
DEFAULT_FRACTIONS: tuple[float, float, float] = (0.6, 0.1, 0.3)
MIN_TESTS = 6

PRE_RUN_JOB_COLUMNS: tuple[str, ...] = (
    "project",
    "job_id",
    "build_id",
    "build_seq",
    "seq",
    "commit_sha",
    "commit_shas",
    "parent_sha",
    "changed_files",
    "lines_added",
    "lines_deleted",
    "n_tests",
    "is_pr",
)
PRE_RUN_TEST_COLUMNS: tuple[str, ...] = ("test_id", "orig_index")

RESULT_ID_COLUMNS: tuple[str, ...] = (
    "ranker",
    "job_id",
    "build_seq",
    "split",
    "is_offender",
    "n_tests",
    "n_failed",
)


class Ranker(Protocol):
    """Anything that orders a job's tests and learns from finished builds."""

    name: str

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> Sequence[int]:
        """Execution order as row positions into `tests` (a permutation of range(len(tests))).
        `tests` holds PRE_RUN_TEST_COLUMNS, sorted by `orig_index`."""
        ...

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        """Results of one finished build: its jobs and all their test runs (full schema)."""
        ...


def assign_splits(
    jobs: pd.DataFrame,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    *,
    split_by: str = "eligible",
    min_tests: int = MIN_TESTS,
) -> pd.Series:
    """Split label per job (indexed like `jobs`), cutting the build sequence into 60/10/30 parts.

    split_by="eligible": each part holds its fraction of the eligible jobs (see `eligible`). Failures
                         cluster in time, so this keeps enough scored jobs in every part. The default.
    split_by="builds":   each part holds its fraction of the builds.
    Either way the cuts fall between builds, so sibling jobs always share a split, and time order holds.
    """
    if len(fractions) != len(SPLITS) or min(fractions) < 0 or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"need {len(SPLITS)} non-negative fractions summing to 1, got {fractions}")
    if split_by == "builds":
        weight = jobs.groupby("build_seq").size().clip(upper=1)
    elif split_by == "eligible":
        weight = eligible(jobs, min_tests).groupby(jobs["build_seq"]).sum()
    else:
        raise ValueError(f"split_by must be 'builds' or 'eligible', got {split_by!r}")
    if weight.sum() == 0:
        raise ValueError(f"no {split_by} to split")
    cum = weight.sort_index().cumsum().to_numpy()
    targets = np.round(np.cumsum(fractions)[:-1] * cum[-1])
    # a part ends with the build that brings it to its target count
    cuts = [int(np.searchsorted(cum, t, side="left")) + 1 if t > 0 else 0 for t in targets]
    builds = weight.sort_index().index.to_numpy()
    label = np.empty(builds.size, dtype=object)
    for name, lo, hi in zip(SPLITS, [0, *cuts], [*cuts, builds.size], strict=True):
        label[lo:hi] = name
    return jobs["build_seq"].map(dict(zip(builds, label, strict=True))).rename("split")


def eligible(jobs: pd.DataFrame, min_tests: int = MIN_TESTS) -> pd.Series:
    """Jobs the metrics are defined and meaningful for: a failing test and at least `min_tests` tests."""
    return jobs["has_failure"] & (jobs["n_tests"] >= min_tests)


OrderFn = Callable[[Mapping[str, Any], pd.DataFrame, np.ndarray, np.ndarray], Sequence[int]]


def _replay(
    name: str,
    order_fn: OrderFn,
    observe_fn: Callable[[pd.DataFrame, pd.DataFrame], None],
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    split: str,
    split_by: str,
    min_tests: int,
    budgets: Sequence[float],
    fractions: Sequence[float],
) -> pd.DataFrame:
    if split not in (*SPLITS, "all"):
        raise ValueError(f"split must be one of {(*SPLITS, 'all')}, got {split!r}")
    jobs = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(jobs, fractions, split_by=split_by, min_tests=min_tests)
    target = pd.Series(True, index=jobs.index) if split == "all" else labels == split
    scored = target & eligible(jobs, min_tests)
    if not scored.any():
        return pd.DataFrame(columns=[*RESULT_ID_COLUMNS, *order_metrics([True], [1.0], budgets)])
    last_build = jobs.loc[scored, "build_seq"].max()

    runs = runs[runs["job_id"].isin(jobs["job_id"])].sort_values(["job_id", "orig_index"])
    runs_of = dict(tuple(runs.groupby("job_id", sort=False)))
    build_of_run = runs["job_id"].map(dict(zip(jobs["job_id"], jobs["build_seq"], strict=True)))
    runs_of_build = dict(tuple(runs.groupby(build_of_run, sort=False)))
    empty_runs = runs.iloc[:0]
    pre_run_cols = [c for c in PRE_RUN_JOB_COLUMNS if c in jobs.columns]

    scored_at = scored.to_numpy()
    rows = []
    for build_seq, build in jobs.groupby("build_seq", sort=True):
        if build_seq > last_build:
            break
        for i in build.index[scored_at[build.index]]:
            job = jobs.loc[i]
            job_runs = runs_of[job["job_id"]]
            tests = job_runs[list(PRE_RUN_TEST_COLUMNS)].reset_index(drop=True)
            failed = job_runs["failed"].to_numpy(dtype=bool)
            durations = job_runs["duration_s"].to_numpy(dtype=float)
            order = np.asarray(order_fn(job[pre_run_cols].to_dict(), tests, failed, durations))
            if order.shape != (len(tests),) or not np.array_equal(np.sort(order), np.arange(len(tests))):
                raise ValueError(f"{name}: order for job {job['job_id']} is not a permutation of its tests")
            rows.append(
                {
                    "ranker": name,
                    "job_id": int(job["job_id"]),
                    "build_seq": int(build_seq),
                    "split": labels[i],
                    "is_offender": bool(job["is_offender"]),
                    "n_tests": len(tests),
                    "n_failed": int(failed.sum()),
                    **order_metrics(failed[order], durations[order], budgets),
                }
            )
        observe_fn(build, runs_of_build.get(build_seq, empty_runs))
    return pd.DataFrame(rows)


def replay(
    ranker: Ranker,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    split: str = "test",
    split_by: str = "eligible",
    min_tests: int = MIN_TESTS,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> pd.DataFrame:
    """Score `ranker` on every eligible job of `split` ("train", "validation", "test" or "all").
    The ranker observes every earlier build, including those of the earlier splits.
    Returns one row per scored job: RESULT_ID_COLUMNS plus the metrics of `order_metrics`."""
    return _replay(
        ranker.name,
        lambda job, tests, _failed, _durations: ranker.order(job, tests),
        ranker.observe,
        jobs,
        runs,
        split=split,
        split_by=split_by,
        min_tests=min_tests,
        budgets=budgets,
        fractions=fractions,
    )


def replay_optimal(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    split: str = "test",
    split_by: str = "eligible",
    min_tests: int = MIN_TESTS,
    budgets: Sequence[float] = DEFAULT_BUDGETS,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> pd.DataFrame:
    """The ceiling on the same jobs as `replay`: each job in `optimal_order`, which reads the verdicts."""
    return _replay(
        "optimal",
        lambda _job, _tests, failed, durations: optimal_order(failed, durations),
        lambda _jobs, _runs: None,
        jobs,
        runs,
        split=split,
        split_by=split_by,
        min_tests=min_tests,
        budgets=budgets,
        fractions=fractions,
    )


def summarize(per_job: pd.DataFrame, by: Sequence[str] = ("ranker",)) -> pd.DataFrame:
    """Mean of every metric per group, on all scored (failing) jobs and on the offenders subset."""
    ids = {*RESULT_ID_COLUMNS, *by}
    metrics = [c for c in per_job.select_dtypes("number").columns if c not in ids]
    parts = []
    for subset, rows in (("failing", per_job), ("offenders", per_job[per_job["is_offender"].astype(bool)])):
        groups = rows.groupby(list(by), sort=False)
        table = groups[metrics].mean()
        table.insert(0, "jobs", groups.size())
        table.insert(0, "subset", subset)
        parts.append(table.reset_index())
    return pd.concat(parts, ignore_index=True)
