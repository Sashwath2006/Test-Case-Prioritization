"""git_diffs against a real throwaway repo: root commit, edit, merge, rename, binary."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd
import pytest

from tcp.ingest.git_diffs import (
    EMPTY_TREE,
    NotARepositoryError,
    build_diffs,
    check_repo,
    commit_exists,
    commit_times,
    first_parent,
    head_commit,
    numstat,
)


def run(repo: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def commit(repo: Path, msg: str) -> str:
    run(repo, "add", "-A")
    run(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", msg)
    return run(repo, "rev-parse", "HEAD")


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    run(r, "init", "-q", "-b", "main")

    # root commit: two files, 3 + 1 lines
    (r / "src").mkdir()
    (r / "src" / "A.java").write_text("a\nb\nc\n")
    (r / "README.md").write_text("hi\n")
    root = commit(r, "root")

    # edit: +2 -1 in one file
    (r / "src" / "A.java").write_text("a\nb2\nc\nd\ne\n")
    edit = commit(r, "edit A")

    # side branch, then a merge back into main
    run(r, "checkout", "-q", "-b", "side")
    (r / "src" / "Side.java").write_text("s\ns\ns\ns\n")
    side = commit(r, "side file")
    run(r, "checkout", "-q", "main")
    (r / "src" / "Main.java").write_text("m\n")
    commit(r, "main file")
    run(r, "-c", "user.email=t@t", "-c", "user.name=t", "merge", "-q", "--no-ff", "-m", "merge side", "side")
    merge = run(r, "rev-parse", "HEAD")

    # rename a file (content unchanged) plus a binary file
    run(r, "mv", "src/A.java", "src/Renamed.java")
    (r / "blob.bin").write_bytes(bytes(range(256)) * 8)
    ren = commit(r, "rename + binary")

    return r, {"root": root, "edit": edit, "side": side, "merge": merge, "ren": ren}


def test_missing_commit_raises(repo):
    r, _ = repo
    assert not commit_exists(r, "0" * 40)
    with pytest.raises(KeyError):
        numstat(r, "0" * 40)


def test_root_commit_diffs_against_empty_tree(repo):
    r, sha = repo
    parent, files, added, deleted = numstat(r, sha["root"])
    assert parent is None  # no parent: all files count as added
    assert sorted(files) == ["README.md", "src/A.java"]
    assert (added, deleted) == (4, 0)
    assert first_parent(r, sha["root"]) is None
    assert EMPTY_TREE.startswith("4b825dc")


def test_ordinary_commit_counts_lines(repo):
    r, sha = repo
    parent, files, added, deleted = numstat(r, sha["edit"])
    assert parent == sha["root"]
    assert files == ["src/A.java"]
    assert (added, deleted) == (3, 1)  # b->b2 counts as 1 add + 1 del, plus d,e


def test_merge_uses_first_parent_as_base(repo):
    r, sha = repo
    parent, files, added, _ = numstat(r, sha["merge"])
    # the base is the mainline parent, not the side branch
    assert parent != sha["side"]
    assert parent == run(r, "rev-parse", f"{sha['merge']}^1")
    # diffing trees, so the files the merge brought into the mainline ARE
    # credited to this build - they are new to the branch CI tested here
    assert files == ["src/Side.java"]
    assert added == 4


def test_rename_reports_new_path_and_binary_counts_zero_lines(repo):
    r, sha = repo
    _, files, added, deleted = numstat(r, sha["ren"])
    assert "src/Renamed.java" in files  # new path, not the old one
    assert "src/A.java" not in files
    assert "blob.bin" in files  # binary file still a change
    assert (added, deleted) == (0, 0)  # pure rename + binary: no line counts


def test_build_diffs_caches_and_reports_missing(repo, tmp_path):
    r, sha = repo
    cache = tmp_path / "interim" / "Demo_diffs.parquet"
    shas = [sha["root"], sha["edit"], sha["edit"], "0" * 40]

    diffs, missing = build_diffs(r, shas, cache=cache)
    assert missing == ["0" * 40]
    assert len(diffs) == 2  # de-duplicated, missing one skipped
    assert cache.exists()

    # second call reuses the cache and only fetches the new sha
    diffs2, missing2 = build_diffs(r, shas + [sha["ren"]], cache=cache)
    assert missing2 == ["0" * 40]
    assert sorted(diffs2["commit_sha"]) == sorted([sha["root"], sha["edit"], sha["ren"]])
    assert pd.read_parquet(cache).shape[0] == 3
    assert diffs2["lines_added"].dtype == "int64"


def test_check_repo_accepts_work_tree_and_bare_repos(repo, tmp_path):
    r, _ = repo
    check_repo(r)
    bare = tmp_path / "bare.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(r), str(bare)], check=True)
    check_repo(bare)


def test_folder_inside_a_repo_is_not_a_repo(repo):
    # git -C would silently fall back to the enclosing repository; build_diffs must refuse instead
    r, _ = repo
    inner = r / "not-a-repo"
    inner.mkdir()
    with pytest.raises(NotARepositoryError):
        check_repo(inner)
    with pytest.raises(NotARepositoryError):
        build_diffs(inner, ["deadbeef"])


def test_head_commit_picks_the_newest_of_a_push(repo):
    r, c = repo
    assert head_commit(r, [c["root"], c["edit"], c["merge"]]) == c["merge"]
    assert head_commit(r, [c["edit"]]) == c["edit"]


def test_commit_times_for_many_shas(repo):
    r, c = repo
    times = commit_times(r, list(c.values()), batch=2)
    assert set(times) == set(c.values())
    assert all(isinstance(v, int) and v > 0 for v in times.values())
    assert times[c["root"]] <= times[c["ren"]]
