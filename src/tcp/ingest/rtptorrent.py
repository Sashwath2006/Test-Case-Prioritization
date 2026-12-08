"""RTPTorrent adapter: the two per-project CSVs into the common schema (tcp.core.schema).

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

from tcp.core.schema import JOBS, MIN_DURATION_S, TEST_RUNS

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


TEST_CSV_COLUMNS = ["job_id", "test", "index", "duration", "count", "failures", "errors", "skipped"]


def read_test_csv(path: Path) -> pd.DataFrame:
    """Read <project>.csv and rename its columns to the canonical names."""
    df = pd.read_csv(path)
    return resolve_columns(df, TEST_CSV_COLUMNS)


def to_test_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the verdict and duration rules (AGENTS.md, "RTPTorrent facts")."""
    runs = pd.DataFrame(
        {
            "job_id": df["job_id"].astype("int64"),
            "test_id": df["test"].astype(str),
            "orig_index": df["index"].astype("int64"),
            "methods_run": df["count"].astype("int64"),
            "failed": (df["failures"] + df["errors"]) > 0,
            "skipped": df["skipped"] >= df["count"],
            "duration_s": np.maximum(df["duration"].astype(float).clip(lower=0), MIN_DURATION_S),
        }
    )
    return runs


def read_commits_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = resolve_columns(df, ["job_id", "commit"])
    df = df[["job_id", "commit"]].copy()
    df["job_id"] = df["job_id"].astype("int64")
    df["commit"] = df["commit"].astype(str).str.strip()
    df = df[df["commit"].str.len() > 0]
    # one commit per job; keep the first if the file repeats a job
    return df.drop_duplicates("job_id", keep="first")


def collapse_duplicate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """RTPTorrent occasionally logs a test class twice in one job (re-run or
    several XML files). The schema demands one row per (job, test), so fold
    them: the class costs the sum of its runs and fails if any run failed."""
    if not runs.duplicated(["job_id", "test_id"]).any():
        return runs
    return (
        runs.groupby(["job_id", "test_id"], as_index=False)
        .agg(
            orig_index=("orig_index", "min"),
            methods_run=("methods_run", "sum"),
            failed=("failed", "any"),
            skipped=("skipped", "all"),
            duration_s=("duration_s", "sum"),
        )
        .sort_values(["job_id", "orig_index"])
        .reset_index(drop=True)
    )


EMPTY_DIFFS = pd.DataFrame(
    {
        "commit_sha": pd.Series(dtype="object"),
        "parent_sha": pd.Series(dtype="object"),
        "changed_files": pd.Series(dtype="object"),
        "lines_added": pd.Series(dtype="int64"),
        "lines_deleted": pd.Series(dtype="int64"),
    }
)


def build_tables(
    raw: Path, project: str, diffs: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both CSVs for `project` and return (jobs, test_runs) in common schema.

    `seq` is the rank of `job_id` (AGENTS.md: the CSVs carry no timestamps;
    Travis job ids increase with time). `diffs` is the per-commit Git data from
    `git_diffs.numstat`, joined on `commit_sha`; when it is absent or a commit
    is missing from it the change columns are neutral (no files, 0 lines), so
    ingest stays usable before the repos are cloned.

    Jobs whose id has no commit in built_commits.csv are dropped: every
    downstream signal needs a commit to diff against.
    """
    pdir = raw / project
    runs = to_test_runs(read_test_csv(pdir / f"{project}.csv"))
    runs = collapse_duplicate_runs(runs)
    commits = read_commits_csv(pdir / "built_commits.csv")

    runs = runs[runs["job_id"].isin(set(commits["job_id"]))].reset_index(drop=True)

    per_job = runs.groupby("job_id").agg(n_tests=("test_id", "size"), has_failure=("failed", "any"))
    jobs = per_job.reset_index().merge(
        commits.rename(columns={"commit": "commit_sha"}), on="job_id", how="left"
    )
    jobs = jobs.sort_values("job_id").reset_index(drop=True)
    jobs.insert(0, "project", project)
    jobs["seq"] = np.arange(len(jobs), dtype="int64")

    d = EMPTY_DIFFS if diffs is None else diffs
    jobs = jobs.merge(
        d[["commit_sha", "parent_sha", "changed_files", "lines_added", "lines_deleted"]],
        on="commit_sha",
        how="left",
    )
    jobs["changed_files"] = jobs["changed_files"].map(
        lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else []
    )
    jobs["lines_added"] = jobs["lines_added"].fillna(0).astype("int64")
    jobs["lines_deleted"] = jobs["lines_deleted"].fillna(0).astype("int64")
    # object dtype keeps None for "no parent": pandas >= 3 would turn None back into NaN in a string column
    parent = jobs["parent_sha"].astype(object)
    jobs["parent_sha"] = parent.where(parent.notna(), None)
    jobs["job_id"] = jobs["job_id"].astype("int64")
    jobs["n_tests"] = jobs["n_tests"].astype("int64")
    jobs["has_failure"] = jobs["has_failure"].astype(bool)

    cols = list(JOBS)
    return jobs[cols], runs[list(TEST_RUNS)].reset_index(drop=True)
