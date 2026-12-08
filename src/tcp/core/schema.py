"""The common schema every input adapter must write.

Two tables per project, joined on job_id:
  jobs.parquet       one row per CI job
  test_runs.parquet  one row per (job, test class)

Time order has two levels. `seq` orders jobs. `build_seq` orders builds: jobs of one build run at the
same time, so a feature for a job may use only jobs from builds with a smaller `build_seq`.
"""

from __future__ import annotations

import pandas as pd
from pandas.api import types as pdt

# column -> type check
JOBS: dict[str, str] = {
    "project": "str",
    "job_id": "int",
    "build_id": "int",  # build key: jobs of one build share it (concurrent, never history for each other)
    "build_seq": "int",  # time order of builds, 0..b-1; the leakage rule works on this
    "seq": "int",  # time order of jobs, 0..n-1, unique
    "commit_sha": "str",  # head commit the job built
    "commit_shas": "list",  # every commit the job built (a push can build several)
    "parent_sha": "str",  # first parent of commit_sha; missing for root commits or without Git data
    "changed_files": "list",  # union of the files changed by commit_shas
    "lines_added": "int",
    "lines_deleted": "int",
    "n_tests": "int",
    "has_failure": "bool",
    "is_offender": "bool",  # broke a run of green builds (a new regression)
    "is_pr": "bool",  # pull-request job
}

TEST_RUNS: dict[str, str] = {
    "job_id": "int",
    "test_id": "str",
    "orig_index": "int",
    "methods_run": "int",
    "failed": "bool",
    "skipped": "bool",
    "duration_s": "float",
}

NULLABLE = {"parent_sha"}
MIN_DURATION_S = 0.01  # floor so log(cost) is defined


class SchemaError(ValueError):
    pass


def _check_type(s: pd.Series, kind: str) -> bool:
    if kind == "int":
        return pdt.is_integer_dtype(s)
    if kind == "float":
        return pdt.is_float_dtype(s)
    if kind == "bool":
        return pdt.is_bool_dtype(s)
    if kind == "str":
        return pdt.is_string_dtype(s) or pdt.is_object_dtype(s)
    if kind == "list":

        def is_list(v: object) -> bool:
            return hasattr(v, "__len__") and not isinstance(v, str)

        return pdt.is_object_dtype(s) and s.dropna().map(is_list).all()
    raise ValueError(kind)


def validate(df: pd.DataFrame, schema: dict[str, str], name: str) -> None:
    missing = [c for c in schema if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")
    for col, kind in schema.items():
        s = df[col]
        if col not in NULLABLE and s.isna().any():
            raise SchemaError(f"{name}.{col}: has nulls")
        if not _check_type(s, kind):
            raise SchemaError(f"{name}.{col}: expected {kind}, got {s.dtype}")


def validate_pair(jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
    """Validate both tables and the links between them."""
    validate(jobs, JOBS, "jobs")
    validate(runs, TEST_RUNS, "test_runs")
    if jobs["job_id"].duplicated().any():
        raise SchemaError("jobs.job_id: not unique")
    if jobs["seq"].duplicated().any():
        raise SchemaError("jobs.seq: not unique (time order has ties)")
    by_seq = jobs.sort_values("seq")
    if (by_seq["build_seq"].diff().dropna() < 0).any():
        raise SchemaError("jobs.build_seq: goes back in time when jobs are ordered by seq")
    if by_seq.groupby("build_id")["build_seq"].nunique().gt(1).any():
        raise SchemaError("jobs.build_id: one build has several build_seq values")
    orphans = set(runs["job_id"]) - set(jobs["job_id"])
    if orphans:
        raise SchemaError(f"test_runs: {len(orphans)} job_ids not in jobs")
    if runs.duplicated(["job_id", "test_id"]).any():
        raise SchemaError("test_runs: duplicate (job_id, test_id)")
    if (runs["duration_s"] < MIN_DURATION_S).any():
        raise SchemaError(f"test_runs.duration_s: values below {MIN_DURATION_S}")
