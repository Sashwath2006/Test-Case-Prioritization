import pandas as pd
import pytest

from tcp.core.schema import JOBS, TEST_RUNS, validate_pair
from tcp.ingest.rtptorrent import TEST_CSV_COLUMNS, build_tables, resolve_columns, to_test_runs


def test_aliases_and_rules():
    raw = pd.DataFrame(
        {
            "travisJobId": [1, 1, 1],
            "testName": ["A", "B", "C"],
            "index": [0, 1, 2],
            "duration": [0.0, -0.2, 2.5],
            "count": [3, 2, 1],
            "failures": [0, 1, 0],
            "errors": [0, 0, 0],
            "skipped": [0, 0, 1],
        }
    )
    df = resolve_columns(raw, TEST_CSV_COLUMNS)
    runs = to_test_runs(df)
    assert runs["failed"].tolist() == [False, True, False]
    assert runs["skipped"].tolist() == [False, False, True]
    assert runs["duration_s"].min() == 0.01


# --- fixture: a miniature RTPTorrent project -------------------------------
# job 300  commit aaa  tests A (pass), B (fail via errors)
# job 100  commit bbb  tests A (pass, logged twice), B (pass)
# job 200  no commit in built_commits.csv  -> must be dropped
PROJECT = "Demo"


@pytest.fixture()
def raw(tmp_path):
    d = tmp_path / PROJECT
    d.mkdir()
    pd.DataFrame(
        {
            "travisJobId": [300, 300, 100, 100, 100, 200],
            "testName": ["pkg.A", "pkg.B", "pkg.A", "pkg.A", "pkg.B", "pkg.A"],
            "index": [0, 1, 0, 0, 1, 0],
            "duration": [1.5, 2.0, 0.4, 0.6, -3.0, 9.0],
            "count": [4, 2, 4, 1, 2, 4],
            "failures": [0, 0, 0, 0, 0, 0],
            "errors": [0, 1, 0, 0, 0, 0],
            "skipped": [0, 0, 0, 0, 2, 0],
        }
    ).to_csv(d / f"{PROJECT}.csv", index=False)
    pd.DataFrame(
        {
            "travisJobId": [100, 300],
            "git_commit": ["bbb", "aaa"],
        }
    ).to_csv(d / "built_commits.csv", index=False)
    return tmp_path


def test_build_tables_schema_and_order(raw):
    jobs, runs = build_tables(raw, PROJECT)

    validate_pair(jobs, runs)
    assert list(jobs.columns) == list(JOBS)
    assert list(runs.columns) == list(TEST_RUNS)

    # job 200 has no commit -> dropped from both tables
    assert jobs["job_id"].tolist() == [100, 300]
    assert 200 not in set(runs["job_id"])

    # seq is the rank of job_id, so the lower job id comes first in time
    assert jobs["seq"].tolist() == [0, 1]
    assert jobs.loc[jobs["job_id"] == 100, "commit_sha"].item() == "bbb"

    # per-job rollups
    assert jobs["n_tests"].tolist() == [2, 2]
    assert jobs["has_failure"].tolist() == [False, True]

    # no diffs supplied -> neutral change columns, not nulls
    assert jobs["changed_files"].map(list).tolist() == [[], []]
    assert jobs["lines_added"].tolist() == [0, 0]


def test_duplicate_test_rows_are_folded(raw):
    _, runs = build_tables(raw, PROJECT)
    a = runs[(runs["job_id"] == 100) & (runs["test_id"] == "pkg.A")]
    assert len(a) == 1  # one row per (job, test)
    assert a["duration_s"].item() == pytest.approx(1.0)  # 0.4 + 0.6
    assert a["methods_run"].item() == 5  # 4 + 1

    # the negative duration is clamped, not dropped
    b = runs[(runs["job_id"] == 100) & (runs["test_id"] == "pkg.B")]
    assert b["duration_s"].item() == pytest.approx(0.01)
    assert bool(b["skipped"].item()) is True  # skipped 2 >= count 2


def test_diffs_join_on_commit(raw):
    diffs = pd.DataFrame(
        {
            "commit_sha": ["aaa"],
            "parent_sha": ["zzz"],
            "changed_files": [["src/main/java/pkg/A.java"]],
            "lines_added": [10],
            "lines_deleted": [2],
        }
    )
    jobs, runs = build_tables(raw, PROJECT, diffs=diffs)
    validate_pair(jobs, runs)
    j300 = jobs[jobs["job_id"] == 300].iloc[0]
    assert j300["changed_files"] == ["src/main/java/pkg/A.java"]
    assert (j300["lines_added"], j300["lines_deleted"]) == (10, 2)
    assert j300["parent_sha"] == "zzz"

    # a commit missing from diffs stays neutral and parent_sha stays null
    j100 = jobs[jobs["job_id"] == 100].iloc[0]
    assert j100["changed_files"] == [] and j100["lines_added"] == 0
    assert j100["parent_sha"] is None
