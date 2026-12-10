"""Point-in-time Git diff text and test-blob token extraction for Change Relevance R (Phase 3).

Keeps all Git / subprocess / Parquet caching I/O in `tcp.ingest`, passing pure token counters and
path mappings into `tcp.core.signals.change`.

Anti-leakage guarantee:
  - Commit diff tokens come strictly from `git diff -U0 -M <first-parent|EMPTY_TREE> <commit_sha>`.
  - Test file paths and file contents come strictly from `git ls-tree -r -z <commit_sha>` and the
    exact `blob_sha` at `<commit_sha>`, never from HEAD or later commits.
  - Because most test files do not change between commits, test blobs are read and tokenized once
    per unique `blob_sha` via a single `git cat-file --batch` pass and cached in `data/interim/`.
"""

from __future__ import annotations

import subprocess
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from tcp.core.signals.change import tokenize
from tcp.ingest.git_diffs import EMPTY_TREE, check_repo, commit_exists

MAX_DIFF_LINES = 2000
MAX_DIFF_TOKENS = 2000
MAX_BLOB_BYTES = 512_000


def _extract_diff_text(repo: Path, sha: str, parent_sha: str | None) -> str:
    """Changed line content (+ and - lines, without +++ / --- headers) for `sha`."""
    base = parent_sha if parent_sha else EMPTY_TREE
    proc = subprocess.run(
        ["git", "-C", str(repo), "diff", "-U0", "-M", base, sha],
        check=True,
        capture_output=True,
    )
    out = proc.stdout.decode("utf-8", errors="replace")
    lines: list[str] = []
    for line in out.splitlines():
        if line.startswith(("+++", "---", "diff --git", "index ", "@@ ", "Binary files")):
            continue
        if line.startswith(("+", "-")):
            lines.append(line[1:])
            if len(lines) >= MAX_DIFF_LINES:
                break
    return "\n".join(lines)


def build_diff_tokens(
    repo: Path,
    commits: pd.DataFrame,
    cache: Path | None = None,
) -> pd.DataFrame:
    """Extract and cache space-joined diff tokens per unique `commit_sha`.

    `commits` must contain columns `commit_sha`, `parent_sha`, and `changed_files`.
    """
    check_repo(repo)
    unique_commits = commits[["commit_sha", "parent_sha", "changed_files"]].drop_duplicates("commit_sha")

    if cache is not None and cache.exists():
        cached = pd.read_parquet(cache)
        known = set(cached["commit_sha"])
        todo = unique_commits[~unique_commits["commit_sha"].isin(known)]
    else:
        cached = None
        todo = unique_commits

    rows: list[dict[str, str]] = []
    for row in todo.itertuples(index=False):
        sha = str(row.commit_sha)
        parent = str(row.parent_sha) if pd.notna(row.parent_sha) and row.parent_sha else None
        raw_changed = row.changed_files
        changed = " ".join(str(f) for f in raw_changed) if raw_changed is not None else ""
        diff_body = _extract_diff_text(repo, sha, parent) if commit_exists(repo, sha) else ""
        tokens = tokenize(f"{changed}\n{diff_body}")[:MAX_DIFF_TOKENS]
        rows.append({"commit_sha": sha, "diff_tokens": " ".join(tokens)})

    fresh = pd.DataFrame(rows, columns=["commit_sha", "diff_tokens"])
    result = fresh if cached is None else pd.concat([cached, fresh], ignore_index=True)
    if cache is not None and len(fresh):
        cache.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(cache, index=False)
    return result


def _list_tree(repo: Path, sha: str) -> list[tuple[str, str]]:
    """Return `(path, blob_sha)` for every blob in the tree of `sha`."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "-z", sha],
        check=True,
        capture_output=True,
    )
    entries: list[tuple[str, str]] = []
    for rec in proc.stdout.split(b"\0"):
        if not rec:
            continue
        meta, _, path_bytes = rec.partition(b"\t")
        parts = meta.decode("utf-8", errors="replace").split()
        if len(parts) >= 3 and parts[1] == "blob":
            entries.append((path_bytes.decode("utf-8", errors="replace"), parts[2]))
    return entries


def resolve_test_path(
    test_id: str,
    tree_paths: Mapping[str, str],
    suffix_index: Mapping[str, list[tuple[str, str]]],
) -> tuple[str, str] | None:
    """Resolve `test_id` to `(repo_path, blob_sha)` at a single commit tree.

    Supports both direct repo-relative paths and Java dotted class names (with optional `$inner`).
    """
    if test_id in tree_paths:
        return test_id, tree_paths[test_id]
    suffix = test_id.split("$", 1)[0].replace(".", "/") + ".java"
    matches = suffix_index.get(suffix)
    if matches:
        # Prefer test source trees when a multi-module repo has duplicate class paths
        for path, blob_sha in matches:
            if "/test/" in path or path.startswith("test/"):
                return path, blob_sha
        return matches[0]
    for path, blob_sha in tree_paths.items():
        if path == suffix or path.endswith("/" + suffix):
            return path, blob_sha
    return None


def _build_suffix_index(
    entries: Sequence[tuple[str, str]],
    wanted_suffixes: set[str],
) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
    tree_paths: dict[str, str] = {}
    suffix_index: dict[str, list[tuple[str, str]]] = {}
    for path, blob_sha in entries:
        tree_paths[path] = blob_sha
        if not path.endswith(".java"):
            continue
        for suffix in wanted_suffixes:
            if path == suffix or path.endswith("/" + suffix):
                suffix_index.setdefault(suffix, []).append((path, blob_sha))
    return tree_paths, suffix_index


def _read_blobs_batch(repo: Path, blob_shas: Sequence[str]) -> dict[str, str]:
    """Read and tokenize unique Git blobs via a single `git cat-file --batch` call."""
    if not blob_shas:
        return {}
    proc = subprocess.Popen(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    payload = ("\n".join(blob_shas) + "\n").encode("utf-8")
    proc.stdin.write(payload)
    proc.stdin.close()

    tokens_by_blob: dict[str, str] = {}
    for expected_sha in blob_shas:
        header = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if not header or header.endswith(" missing"):
            tokens_by_blob[expected_sha] = ""
            continue
        parts = header.split()
        size = int(parts[2])
        raw = proc.stdout.read(size)
        proc.stdout.read(1)  # trailing LF after blob content
        if size > MAX_BLOB_BYTES:
            tokens_by_blob[expected_sha] = ""
            continue
        text = raw.decode("utf-8", errors="replace")
        tokens_by_blob[expected_sha] = " ".join(tokenize(text))

    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise subprocess.CalledProcessError(proc.returncode, proc.args, stderr=err)
    return tokens_by_blob


def build_commit_test_blobs(
    repo: Path,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    commit_tests_cache: Path | None = None,
    blobs_cache: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resolve and cache point-in-time `(commit_sha, test_id, test_path, blob_sha)` and
    `(blob_sha, blob_tokens)` for every commit and its tests.
    """
    check_repo(repo)
    job_commits = jobs[["job_id", "commit_sha"]].drop_duplicates()
    needed = runs[["job_id", "test_id"]].merge(job_commits, on="job_id", how="inner")
    tests_by_commit = needed.groupby("commit_sha")["test_id"].apply(lambda s: sorted(set(s))).to_dict()

    if commit_tests_cache is not None and commit_tests_cache.exists():
        cached_ct = pd.read_parquet(commit_tests_cache)
        known_commits = set(cached_ct["commit_sha"])
        todo_commits = [sha for sha in tests_by_commit if sha not in known_commits]
    else:
        cached_ct = None
        todo_commits = list(tests_by_commit)

    ct_rows: list[dict[str, str]] = []
    for sha in todo_commits:
        tids = tests_by_commit[sha]
        if not commit_exists(repo, sha):
            for tid in tids:
                ct_rows.append(
                    {
                        "commit_sha": sha,
                        "test_id": tid,
                        "test_path": "",
                        "blob_sha": "",
                    }
                )
            continue
        entries = _list_tree(repo, sha)
        wanted_suffixes = {tid.split("$", 1)[0].replace(".", "/") + ".java" for tid in tids}
        tree_paths, suffix_index = _build_suffix_index(entries, wanted_suffixes)
        for tid in tids:
            resolved = resolve_test_path(tid, tree_paths, suffix_index)
            if resolved is not None:
                path, blob_sha = resolved
                ct_rows.append(
                    {
                        "commit_sha": sha,
                        "test_id": tid,
                        "test_path": path,
                        "blob_sha": blob_sha,
                    }
                )
            else:
                ct_rows.append(
                    {
                        "commit_sha": sha,
                        "test_id": tid,
                        "test_path": "",
                        "blob_sha": "",
                    }
                )

    fresh_ct = pd.DataFrame(ct_rows, columns=["commit_sha", "test_id", "test_path", "blob_sha"])
    commit_tests = fresh_ct if cached_ct is None else pd.concat([cached_ct, fresh_ct], ignore_index=True)
    if commit_tests_cache is not None and len(fresh_ct):
        commit_tests_cache.parent.mkdir(parents=True, exist_ok=True)
        commit_tests.to_parquet(commit_tests_cache, index=False)

    all_blobs = sorted({b for b in commit_tests["blob_sha"] if b})
    if blobs_cache is not None and blobs_cache.exists():
        cached_blobs = pd.read_parquet(blobs_cache)
        known_blobs = set(cached_blobs["blob_sha"])
        todo_blobs = [b for b in all_blobs if b not in known_blobs]
    else:
        cached_blobs = None
        todo_blobs = all_blobs

    tokens_by_blob = _read_blobs_batch(repo, todo_blobs)
    fresh_blobs = pd.DataFrame(
        [{"blob_sha": b, "blob_tokens": tokens_by_blob[b]} for b in todo_blobs],
        columns=["blob_sha", "blob_tokens"],
    )
    blobs = fresh_blobs if cached_blobs is None else pd.concat([cached_blobs, fresh_blobs], ignore_index=True)
    if blobs_cache is not None and len(fresh_blobs):
        blobs_cache.parent.mkdir(parents=True, exist_ok=True)
        blobs.to_parquet(blobs_cache, index=False)

    return commit_tests, blobs


class ProjectChangeContext:
    """In-memory lookup of point-in-time diff tokens, test paths, and test token counts."""

    def __init__(
        self,
        diff_tokens_df: pd.DataFrame,
        commit_tests_df: pd.DataFrame,
        blobs_df: pd.DataFrame,
    ) -> None:
        self._diff_tokens: dict[str, Counter[str]] = {
            str(r.commit_sha): Counter(str(r.diff_tokens).split())
            for r in diff_tokens_df.itertuples(index=False)
        }
        blob_counts: dict[str, Counter[str]] = {
            str(r.blob_sha): Counter(str(r.blob_tokens).split()) for r in blobs_df.itertuples(index=False)
        }
        self._test_paths: dict[str, dict[str, str]] = {}
        self._test_counts: dict[str, dict[str, Counter[str]]] = {}
        for r in commit_tests_df.itertuples(index=False):
            sha = str(r.commit_sha)
            tid = str(r.test_id)
            path = str(r.test_path)
            blob = str(r.blob_sha)
            if path:
                self._test_paths.setdefault(sha, {})[tid] = path
            if blob and blob in blob_counts:
                self._test_counts.setdefault(sha, {})[tid] = blob_counts[blob]

    def diff_tokens(self, commit_sha: str) -> Counter[str]:
        return self._diff_tokens.get(commit_sha, Counter())

    def test_paths(self, commit_sha: str) -> dict[str, str]:
        return self._test_paths.get(commit_sha, {})

    def test_token_counts(self, commit_sha: str) -> dict[str, Counter[str]]:
        return self._test_counts.get(commit_sha, {})


def load_change_context(
    repo: Path,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    interim_dir: Path,
    project: str,
) -> ProjectChangeContext:
    """Build (or load cached) diff tokens and point-in-time test blobs for `project`."""
    diff_df = build_diff_tokens(
        repo,
        jobs,
        cache=interim_dir / f"{project}_diff_tokens.parquet",
    )
    ct_df, blobs_df = build_commit_test_blobs(
        repo,
        jobs,
        runs,
        commit_tests_cache=interim_dir / f"{project}_commit_tests.parquet",
        blobs_cache=interim_dir / f"{project}_blobs.parquet",
    )
    return ProjectChangeContext(diff_df, ct_df, blobs_df)
