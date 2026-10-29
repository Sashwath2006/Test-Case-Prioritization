"""RTPTorrent adapter (Phase 1, Sat 24 Oct).

Layout per the RTPTorrent paper (Mattis et al., MSR 2020, Fig. 1):
  <raw>/<project>/<project>.csv        job_id, test, index, duration, count, failures, errors, skipped
  <raw>/<project>/built_commits.csv    job_id -> commit sha
  <raw>/repo/<project>/                 Git repository
Column names in the real files may differ slightly; ALIASES maps them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .schema import MIN_DURATION_S

# canonical name -> accepted spellings (compared case-insensitively)
ALIASES: dict[str, list[str]] = {
    "job_id": ["job_id", "jobid", "travisjobid", "tr_job_id", "job"],
    "test": ["test", "testname", "test_name", "testcase"],
    "index": ["index", "idx", "position"],
    "duration": ["duration", "time", "elapsed"],
    "count": ["count", "tests", "methods"],
    "failures": ["failures", "failed"],
    "errors": ["errors", "error"],
    "skipped": ["skipped", "skip"],
    "commit": ["commit", "commit_id", "sha", "git_commit", "git_trigger_commit"],
}


def resolve_columns(df: pd.DataFrame, wanted: list[str]) -> pd.DataFrame:
    """Rename df's columns to canonical names; raise if any wanted one is absent."""
    lower = {c.lower().strip(): c for c in df.columns}
    rename, missing = {}, []
    for canon in wanted:
        hit = next((lower[a] for a in ALIASES[canon] if a in lower), None)
        if hit is None:
            missing.append(canon)
        else:
            rename[hit] = canon
    if missing:
        raise KeyError(f"columns {missing} not found; file has {list(df.columns)}")
    return df.rename(columns=rename)


def find_projects(raw: Path) -> dict[str, Path]:
    """Return {project: test csv path} for every <project>/<project>.csv under raw."""
    out = {}
    for d in sorted(p for p in raw.iterdir() if p.is_dir() and p.name != "repo"):
        csv = d / f"{d.name}.csv"
        if csv.exists():
            out[d.name] = csv
    return out


def read_test_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return resolve_columns(df, ["job_id", "test", "index", "duration", "count", "failures", "errors", "skipped"])


def to_test_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the verdict and duration rules from the Phase 1 plan."""
    runs = pd.DataFrame({
        "job_id": df["job_id"].astype("int64"),
        "test_id": df["test"].astype(str),
        "orig_index": df["index"].astype("int64"),
        "methods_run": df["count"].astype("int64"),
        "failed": (df["failures"] + df["errors"]) > 0,
        "skipped": df["skipped"] >= df["count"],
        "duration_s": np.maximum(df["duration"].astype(float).clip(lower=0), MIN_DURATION_S),
    })
    return runs


def build_tables(raw: Path, project: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TODO (Sat 24 Oct): read both CSVs, add seq, join diffs from git_diffs, return (jobs, test_runs)."""
    raise NotImplementedError
