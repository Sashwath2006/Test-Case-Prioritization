"""Per-job Git diffs (Phase 1).

For each job's commit: check it exists (git cat-file -e), take its first parent,
run `git diff --numstat -M -z`, and cache per project to
`data/interim/<project>_diffs.parquet`.

First parent only: `git diff <first-parent> <merge>` compares trees, so a merge
commit is credited with everything the side branch brought into the mainline —
those files are new to the branch this build tested. The second parent is never
used as the base, which would instead credit the merge with the mainline's own
commits since the branch point.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

# git's empty tree; diffing a root commit against it yields "all files added"
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

DIFF_COLUMNS = ["commit_sha", "parent_sha", "changed_files", "lines_added", "lines_deleted"]


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def check_repo(repo: Path) -> None:
    """Raise NotARepositoryError unless `repo` is itself a Git repository (bare or with a work tree).

    Without this check, `git -C <folder>` on a folder that is not a repository silently uses the nearest
    repository above it, e.g. this project's own, and every commit looks "missing".
    """
    r = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--absolute-git-dir"], capture_output=True, text=True
    )
    git_dir = Path(r.stdout.strip()).resolve() if r.returncode == 0 else None
    if git_dir not in {repo.resolve(), (repo / ".git").resolve()}:
        raise NotARepositoryError(f"{repo} is not a Git repository (git resolved it to {git_dir})")


class NotARepositoryError(ValueError):
    pass


def commit_exists(repo: Path, sha: str) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    return r.returncode == 0


def first_parent(repo: Path, sha: str) -> str | None:
    """The commit's first parent, or None for a root commit."""
    out = git(repo, "rev-list", "--parents", "-n", "1", sha).split()
    return out[1] if len(out) > 1 else None


def head_commit(repo: Path, shas: list[str]) -> str:
    """The newest of several commits a job built: the first of them in topological order (a commit no
    other given commit descends from)."""
    if len(shas) == 1:
        return shas[0]
    return git(repo, "rev-list", "--topo-order", "-n", "1", *sorted(shas)).strip()


def commit_times(repo: Path, shas: list[str], batch: int = 200) -> dict[str, int]:
    """Committer time (Unix seconds) of each commit, asked of Git in batches."""
    out: dict[str, int] = {}
    shas = sorted(set(shas))
    for i in range(0, len(shas), batch):
        for line in git(
            repo, "log", "--no-walk=unsorted", "--format=%H %ct", *shas[i : i + batch]
        ).splitlines():
            sha, ts = line.split()
            out[sha] = int(ts)
    return out


def parse_numstat_z(out: str) -> tuple[list[str], int, int]:
    """Parse `git diff --numstat -M -z` output.

    Records are "<add>\\t<del>\\t<path>\\0"; for a rename the path field is empty
    and two more NUL-terminated fields follow (old path, then new path). Binary
    files report "-" for both counts: the file is still a change, so it is kept
    in changed_files and contributes 0 lines.

    A rename contributes only its new path, which is where the code lives in
    this commit's tree and so is what a test's name or package is matched
    against downstream.
    """
    tokens = out.split("\0")
    files: list[str] = []
    added = deleted = 0
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok:
            i += 1
            continue
        parts = tok.split("\t")
        if len(parts) < 3:
            i += 1
            continue
        a, d, path = parts[0], parts[1], parts[2]
        if path == "":  # rename/copy: old and new paths follow as separate fields
            path = tokens[i + 2] if i + 2 < len(tokens) else tokens[i + 1]
            i += 3
        else:
            i += 1
        files.append(path)
        if a != "-":
            added += int(a)
        if d != "-":
            deleted += int(d)
    return files, added, deleted


def numstat(repo: Path, sha: str) -> tuple[str | None, list[str], int, int]:
    """Return (parent_sha, changed_files, lines_added, lines_deleted) for `sha`.

    Raises KeyError if the commit is not in the repo, so callers can count
    missing commits for Gate 1 instead of silently scoring them as "no change".
    """
    if not commit_exists(repo, sha):
        raise KeyError(f"commit {sha} not in {repo}")
    parent = first_parent(repo, sha)
    base = parent if parent is not None else EMPTY_TREE
    out = git(repo, "diff", "--numstat", "-M", "-z", base, sha)
    files, added, deleted = parse_numstat_z(out)
    return parent, files, added, deleted


def build_diffs(repo: Path, shas: list[str], cache: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """numstat every sha (de-duplicated), reusing and extending `cache`.

    Returns (diffs, missing) where `missing` lists shas absent from the repo —
    Gate 1 requires that to be under 5% of jobs.
    """
    check_repo(repo)
    if cache is not None and cache.exists():
        cached = pd.read_parquet(cache)
        known = set(cached["commit_sha"])
        todo = [s for s in dict.fromkeys(shas) if s not in known]
    else:
        cached, todo = None, list(dict.fromkeys(shas))

    rows, missing = [], []
    for sha in todo:
        try:
            parent, files, added, deleted = numstat(repo, sha)
        except KeyError:
            missing.append(sha)
            continue
        rows.append(
            {
                "commit_sha": sha,
                "parent_sha": parent,
                "changed_files": files,
                "lines_added": added,
                "lines_deleted": deleted,
            }
        )

    fresh = pd.DataFrame(rows, columns=DIFF_COLUMNS)
    fresh["lines_added"] = fresh["lines_added"].astype("int64")
    fresh["lines_deleted"] = fresh["lines_deleted"].astype("int64")
    diffs = fresh if cached is None else pd.concat([cached, fresh], ignore_index=True)

    if cache is not None and len(fresh):
        cache.parent.mkdir(parents=True, exist_ok=True)
        diffs.to_parquet(cache, index=False)
    return diffs, missing
