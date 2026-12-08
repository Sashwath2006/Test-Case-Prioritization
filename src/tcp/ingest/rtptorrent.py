"""RTPTorrent v1.0 adapter: one project's files into the common schema (tcp.core.schema).

Layout under data/raw/rtptorrent/ (unpacked by scripts/extract_rtptorrent.py):

  tr_all_built_commits.csv                     tr_job_id, git_commit_id (n:m: a job can build several)
  <user>@<project>/<user>@<project>.csv        travisJobId, testName, index, duration, count,
                                               failures, errors, skipped
  <user>@<project>/<user>@<project>-patches.csv     sha, name: files changed by each commit
  <user>@<project>/<user>@<project>-offenders.csv   tr_job_id: jobs that broke a run of green builds
  <user>@<project>/<user>@<project>-pr.csv          tr_job_id: pull-request jobs
  <user>@<project>/baseline/<project>@<strategy>.csv published orderings of the failing jobs
  repo/<user>@<project>/                       bare Git repository

Projects are named by their short name (`okhttp`), matched case-insensitively to `<user>@<project>`.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from tcp.core.schema import JOBS, MIN_DURATION_S, TEST_RUNS

BUILT_COMMITS = "tr_all_built_commits.csv"
# Sibling jobs of one Travis build get consecutive ids (build id + 1, + 2, ...) and build the same commits.
MAX_SIBLING_GAP = 10

# canonical name -> accepted spellings (compared case-insensitively)
ALIASES: dict[str, list[str]] = {
    "job_id": ["job_id", "jobid", "travisjobid", "tr_job_id", "job"],
    "build_id": ["build_id", "travisbuildid", "tr_build_id"],
    "test": ["test", "testname", "test_name", "testcase"],
    "index": ["index", "idx", "position"],
    "duration": ["duration", "time", "elapsed"],
    "count": ["count", "tests", "methods"],
    "failures": ["failures", "failed"],
    "errors": ["errors", "error"],
    "skipped": ["skipped", "skip"],
    "commit": ["commit", "commit_id", "git_commit_id", "sha", "git_commit", "git_trigger_commit"],
    "path": ["name", "path", "file", "filename"],
}

TEST_CSV_COLUMNS = ["job_id", "test", "index", "duration", "count", "failures", "errors", "skipped"]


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


# --- locating files ------------------------------------------------------------------------------


def find_projects(raw: Path) -> dict[str, Path]:
    """{short name: project folder} for every <user>@<project>/<user>@<project>.csv under raw."""
    out = {}
    for d in sorted(p for p in raw.iterdir() if p.is_dir() and "@" in p.name):
        if (d / f"{d.name}.csv").exists():
            out[d.name.split("@", 1)[1]] = d
    return out


def project_folder(raw: Path, project: str) -> Path:
    """The <user>@<project> folder for a short project name (case-insensitive)."""
    for short, folder in find_projects(raw).items():
        if short.lower() == project.lower():
            return folder
    raise KeyError(f"project {project!r} not found under {raw}")


def repo_path(raw: Path, project: str) -> Path:
    return raw / "repo" / project_folder(raw, project).name


# --- reading -------------------------------------------------------------------------------------


def read_test_csv(path: Path) -> pd.DataFrame:
    """Read <user>@<project>.csv and rename its columns to the canonical names."""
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


def read_built_commits(path: Path, job_ids: Iterable[int], chunksize: int = 1_000_000) -> pd.DataFrame:
    """Rows (job_id, commit_sha) of the shared n:m file for the given jobs, read in chunks (the file is
    about 300 MB for all projects)."""
    wanted = set(int(j) for j in job_ids)
    parts = []
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str):
        chunk = resolve_columns(chunk, ["job_id", "commit"])
        chunk = chunk[["job_id", "commit"]].dropna()
        chunk["job_id"] = chunk["job_id"].astype("int64")
        parts.append(chunk[chunk["job_id"].isin(wanted)])
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["job_id", "commit"])
    out = out.rename(columns={"commit": "commit_sha"})
    out["commit_sha"] = out["commit_sha"].str.strip()
    out = out[out["commit_sha"].str.len() > 0]
    return out.drop_duplicates().reset_index(drop=True)


def read_patches(path: Path) -> pd.DataFrame:
    """Rows (commit_sha, path): the files each commit changed."""
    df = resolve_columns(pd.read_csv(path, dtype=str), ["commit", "path"])
    df = df[["commit", "path"]].dropna().rename(columns={"commit": "commit_sha"})
    return df.drop_duplicates().reset_index(drop=True)


def read_job_list(path: Path) -> set[int]:
    """Job ids from a one-column list such as -offenders.csv or -pr.csv (empty set if absent)."""
    if not path.exists():
        return set()
    df = resolve_columns(pd.read_csv(path), ["job_id"])
    return set(df["job_id"].dropna().astype("int64"))


def read_baseline_builds(folder: Path) -> pd.DataFrame:
    """Travis's real (job_id, build_id) pairs. The baseline files list only the failing jobs, so this
    is used to check `infer_builds`, not to replace it."""
    files = sorted((folder / "baseline").glob("*@untreated.csv"))
    if not files:
        return pd.DataFrame({"job_id": pd.Series(dtype="int64"), "build_id": pd.Series(dtype="int64")})
    df = resolve_columns(pd.read_csv(files[0]), ["job_id", "build_id"])
    return df[["job_id", "build_id"]].drop_duplicates().astype("int64").reset_index(drop=True)


PUBLISHED_STRATEGIES: tuple[str, ...] = (
    "untreated",
    "recently-failed",
    "random",
    "optimal-failure",
    "optimal-failure-duration",
    "matrix-naive",
    "matrix-conditional-prob",
)


def read_published_orders(folder: Path, strategy: str) -> dict[int, list[str]]:
    """The order RTPTorrent publishes for one strategy: {job_id: [test, ...] in execution order}.
    The files cover the failing jobs that have commits; `index` is the position in the order."""
    if strategy not in PUBLISHED_STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {PUBLISHED_STRATEGIES}")
    files = sorted((folder / "baseline").glob(f"*@{strategy}.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one baseline/*@{strategy}.csv in {folder}, found {len(files)}")
    df = resolve_columns(pd.read_csv(files[0]), ["job_id", "test", "index"])
    df = df.sort_values(["job_id", "index"], kind="stable")
    return {int(j): g["test"].tolist() for j, g in df.groupby("job_id", sort=False)}


# --- builds --------------------------------------------------------------------------------------


def infer_builds(job_commits: dict[int, frozenset[str]], max_gap: int = MAX_SIBLING_GAP) -> dict[int, int]:
    """Group jobs into builds: walking job ids upwards, a job joins the previous job's build when its id
    is at most `max_gap` higher and it built exactly the same commits. Returns {job_id: build key},
    where the key is the smallest job id in the build."""
    out: dict[int, int] = {}
    prev_job, prev_commits, key = None, None, None
    for job in sorted(job_commits):
        commits = job_commits[job]
        if prev_job is None or job - prev_job > max_gap or commits != prev_commits:
            key = job
        out[job] = key
        prev_job, prev_commits = job, commits
    return out


def compare_builds(inferred: dict[int, int], real: pd.DataFrame) -> dict[str, float]:
    """Check inferred builds against Travis build ids where those are known.

    - agreement: share of known jobs whose inferred build holds exactly the same known jobs.
    - split_builds: Travis builds spread over several inferred builds. This is the dangerous error: a
      job could then learn from a sibling that ran at the same time.
    - merged_builds: inferred builds spanning several Travis builds. Harmless for leakage (it only hides
      some history); in RTPTorrent these are a push build and a pull-request build of the same commits,
      started moments apart.
    """
    real = real[real["job_id"].isin(inferred)]
    if real.empty:
        return {"agreement": float("nan"), "split_builds": 0, "merged_builds": 0}
    by_real = real.groupby("build_id")["job_id"].apply(frozenset).to_dict()
    by_inferred: dict[int, set[int]] = {}
    real_of = dict(zip(real["job_id"], real["build_id"], strict=True))
    for job in real["job_id"]:
        by_inferred.setdefault(inferred[job], set()).add(job)
    hits = sum(frozenset(by_inferred[inferred[job]]) == by_real[build] for job, build in real_of.items())
    return {
        "agreement": hits / len(real),
        "split_builds": sum(len({inferred[j] for j in jobs}) > 1 for jobs in by_real.values()),
        "merged_builds": sum(len({real_of[j] for j in jobs}) > 1 for jobs in by_inferred.values()),
    }


# --- assembling the tables -----------------------------------------------------------------------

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
    raw: Path,
    project: str,
    built_commits: pd.DataFrame,
    diffs: pd.DataFrame | None = None,
    heads: dict[int, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (jobs, test_runs) in the common schema for one project.

    - Jobs without any commit in `built_commits` are dropped: every change signal needs a commit.
    - `changed_files` is the union of the files changed by all of a job's commits (`-patches.csv`).
    - `commit_sha` is the head commit: `heads[job_id]` when given (scripts/build_data.py asks Git for
      jobs that built several commits), else the job's only commit, else the first in sorted order.
    - `lines_added` / `lines_deleted` add up `diffs` (git numstat per commit) over the job's commits;
      without `diffs` they are 0 and `parent_sha` is missing.
    - `seq` is the rank of job_id; `build_id` comes from `infer_builds`; `build_seq` ranks the builds.
    """
    folder = project_folder(raw, project)
    runs = collapse_duplicate_runs(to_test_runs(read_test_csv(folder / f"{folder.name}.csv")))

    commits = built_commits[built_commits["job_id"].isin(set(runs["job_id"]))]
    commit_sets = commits.groupby("job_id")["commit_sha"].apply(frozenset).to_dict()
    runs = runs[runs["job_id"].isin(commit_sets)].reset_index(drop=True)

    jobs = (
        runs.groupby("job_id")
        .agg(n_tests=("test_id", "size"), has_failure=("failed", "any"))
        .reset_index()
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    jobs.insert(0, "project", project)
    jobs["seq"] = np.arange(len(jobs), dtype="int64")
    builds = infer_builds({j: commit_sets[j] for j in jobs["job_id"]})
    jobs["build_id"] = jobs["job_id"].map(builds).astype("int64")
    jobs["build_seq"] = jobs["build_id"].rank(method="dense").astype("int64") - 1

    heads = heads or {}
    jobs["commit_shas"] = jobs["job_id"].map(lambda j: sorted(commit_sets[j]))
    jobs["commit_sha"] = [
        heads.get(j, shas[0]) for j, shas in zip(jobs["job_id"], jobs["commit_shas"], strict=True)
    ]

    patches = read_patches(folder / f"{folder.name}-patches.csv")
    files_by_commit = patches.groupby("commit_sha")["path"].apply(set).to_dict()
    jobs["changed_files"] = jobs["commit_shas"].map(
        lambda shas: sorted(set().union(*(files_by_commit.get(s, set()) for s in shas)))
    )

    d = (EMPTY_DIFFS if diffs is None else diffs).set_index("commit_sha")
    added, deleted = d["lines_added"].to_dict(), d["lines_deleted"].to_dict()
    parents = d["parent_sha"].to_dict()
    jobs["lines_added"] = jobs["commit_shas"].map(lambda shas: int(sum(added.get(s, 0) for s in shas)))
    jobs["lines_deleted"] = jobs["commit_shas"].map(lambda shas: int(sum(deleted.get(s, 0) for s in shas)))
    # object dtype keeps None for "no parent": pandas >= 3 would turn None into NaN in a string column
    parent = jobs["commit_sha"].map(lambda s: parents.get(s)).astype(object)
    jobs["parent_sha"] = parent.where(parent.notna(), None)

    offenders = read_job_list(folder / f"{folder.name}-offenders.csv")
    prs = read_job_list(folder / f"{folder.name}-pr.csv")
    jobs["is_offender"] = jobs["job_id"].isin(offenders)
    jobs["is_pr"] = jobs["job_id"].isin(prs)
    jobs["job_id"] = jobs["job_id"].astype("int64")
    jobs["n_tests"] = jobs["n_tests"].astype("int64")
    jobs["has_failure"] = jobs["has_failure"].astype(bool)

    return jobs[list(JOBS)], runs[list(TEST_RUNS)].reset_index(drop=True)
