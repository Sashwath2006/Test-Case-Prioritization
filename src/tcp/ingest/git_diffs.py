"""Per-job Git diffs (Phase 1, Sat 24 Oct).

For each job's commit: check it exists (git cat-file -e), take its first parent,
run `git diff --numstat -M parent sha`, cache to data/interim/<project>_diffs.parquet.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


def commit_exists(repo: Path, sha: str) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    return r.returncode == 0


def numstat(repo: Path, sha: str) -> tuple[str | None, list[str], int, int]:
    """TODO (Sat 24 Oct): return (parent_sha, changed_files, lines_added, lines_deleted)."""
    raise NotImplementedError
