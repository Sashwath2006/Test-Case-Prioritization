"""The common schema every input adapter must write.

Two tables per project, joined on job_id:
  jobs.parquet       one row per CI job
  test_runs.parquet  one row per (job, test class)
"""

from __future__ import annotations

import pandas as pd
from pandas.api import types as pdt

# column -> type check
JOBS: dict[str, str] = {
    "project": "str",
    "job_id": "int",
    "seq": "int",  # time order, 0..n-1, unique
    "commit_sha": "str",
    "parent_sha": "str",  # may be missing for root commits
    "changed_files": "list",
    "lines_added": "int",
    "lines_deleted": "int",
    "n_tests": "int",
    "has_failure": "bool",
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
    orphans = set(runs["job_id"]) - set(jobs["job_id"])
    if orphans:
        raise SchemaError(f"test_runs: {len(orphans)} job_ids not in jobs")
    if runs.duplicated(["job_id", "test_id"]).any():
        raise SchemaError("test_runs: duplicate (job_id, test_id)")
    if (runs["duration_s"] < MIN_DURATION_S).any():
        raise SchemaError(f"test_runs.duration_s: values below {MIN_DURATION_S}")
