import pandas as pd
import pytest

from tcp.core.schema import JOBS, TEST_RUNS, validate_pair
from tcp.ingest.rtptorrent import (
    TEST_CSV_COLUMNS,
    build_tables,
    compare_builds,
    find_projects,
    infer_builds,
    project_folder,
    read_baseline_builds,
    read_built_commits,
    read_published_orders,
    resolve_columns,
    to_test_runs,
)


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


# --- fixture: a miniature RTPTorrent v1.0 archive --------------------------------------------------
# job 100  commit bbb          tests A (pass, logged twice), B (pass)
# job 200  no commit           -> dropped
# job 300  commits aaa + ccc   tests A (pass), B (fail via errors); offender
# job 301  commits aaa + ccc   sibling of 300 (same build): tests A (pass)
# job 400  commit ddd          tests A (pass); pull request; ddd changed no files
FOLDER = "acme@Demo"


@pytest.fixture()
def raw(tmp_path):
    d = tmp_path / FOLDER
    (d / "baseline").mkdir(parents=True)
    pd.DataFrame(
        {
            "travisJobId": [300, 300, 100, 100, 100, 200, 301, 400],
            "testName": ["pkg.A", "pkg.B", "pkg.A", "pkg.A", "pkg.B", "pkg.A", "pkg.A", "pkg.A"],
            "index": [0, 1, 0, 0, 1, 0, 0, 0],
            "duration": [1.5, 2.0, 0.4, 0.6, -3.0, 9.0, 1.0, 2.0],
            "count": [4, 2, 4, 1, 2, 4, 4, 4],
            "failures": [0, 0, 0, 0, 0, 0, 0, 0],
            "errors": [0, 1, 0, 0, 0, 0, 0, 0],
            "skipped": [0, 0, 0, 0, 2, 0, 0, 0],
        }
    ).to_csv(d / f"{FOLDER}.csv", index=False)
    pd.DataFrame(
        {
            "tr_job_id": [100, 300, 300, 301, 301, 400, 999],
            "git_commit_id": ["bbb", "aaa", "ccc", "ccc", "aaa", "ddd", "zzz"],
        }
    ).to_csv(tmp_path / "tr_all_built_commits.csv", index=False)
    pd.DataFrame(
        {
            "sha": ["aaa", "ccc", "ccc", "bbb"],
            "name": ["src/A.java", "src/C.java", "src/A.java", "src/B.java"],
        }
    ).to_csv(d / f"{FOLDER}-patches.csv", index=False)
    pd.DataFrame({"tr_job_id": [300]}).to_csv(d / f"{FOLDER}-offenders.csv", index=False)
    pd.DataFrame({"tr_job_id": [400]}).to_csv(d / f"{FOLDER}-pr.csv", index=False)
    pd.DataFrame(
        {
            "travisBuildNumber": [7, 7],
            "travisBuildId": [299, 299],
            "travisJobId": [300, 301],
            "testName": ["a", "a"],
        }
    ).to_csv(d / "baseline" / "Demo@untreated.csv", index=False)
    return tmp_path


def built(raw):
    return read_built_commits(raw / "tr_all_built_commits.csv", [100, 200, 300, 301, 400])


def test_projects_are_found_by_short_name(raw):
    assert find_projects(raw) == {"Demo": raw / FOLDER}
    assert project_folder(raw, "demo") == raw / FOLDER
    with pytest.raises(KeyError):
        project_folder(raw, "okhttp")


def test_built_commits_keep_the_n_to_m_rows_of_the_wanted_jobs(raw):
    b = built(raw)
    assert sorted(map(tuple, b.to_numpy().tolist())) == [
        (100, "bbb"),
        (300, "aaa"),
        (300, "ccc"),
        (301, "aaa"),
        (301, "ccc"),
        (400, "ddd"),
    ]


def test_build_tables_schema_order_and_builds(raw):
    jobs, runs = build_tables(raw, "Demo", built(raw))

    validate_pair(jobs, runs)
    assert list(jobs.columns) == list(JOBS)
    assert list(runs.columns) == list(TEST_RUNS)

    # job 200 has no commit -> dropped from both tables
    assert jobs["job_id"].tolist() == [100, 300, 301, 400]
    assert 200 not in set(runs["job_id"])

    # jobs in time order; 300 and 301 are one build (consecutive ids, same commits)
    assert jobs["seq"].tolist() == [0, 1, 2, 3]
    assert jobs["build_id"].tolist() == [100, 300, 300, 400]
    assert jobs["build_seq"].tolist() == [0, 1, 1, 2]

    # per-job rollups and flags
    assert jobs["n_tests"].tolist() == [2, 2, 1, 1]
    assert jobs["has_failure"].tolist() == [False, True, False, False]
    assert jobs["is_offender"].tolist() == [False, True, False, False]
    assert jobs["is_pr"].tolist() == [False, False, False, True]


def test_changed_files_are_the_union_over_a_jobs_commits(raw):
    jobs, _ = build_tables(raw, "Demo", built(raw))
    by_job = jobs.set_index("job_id")
    assert by_job.loc[300, "commit_shas"] == ["aaa", "ccc"]
    assert by_job.loc[300, "changed_files"] == ["src/A.java", "src/C.java"]
    assert by_job.loc[100, "changed_files"] == ["src/B.java"]
    assert by_job.loc[400, "changed_files"] == []  # ddd changed no files


def test_heads_and_diffs(raw):
    diffs = pd.DataFrame(
        {
            "commit_sha": ["aaa", "ccc"],
            "parent_sha": ["p0", "aaa"],
            "changed_files": [["src/A.java"], ["src/C.java", "src/A.java"]],
            "lines_added": [10, 5],
            "lines_deleted": [2, 1],
        }
    )
    jobs, runs = build_tables(raw, "Demo", built(raw), diffs=diffs, heads={300: "ccc", 301: "ccc"})
    validate_pair(jobs, runs)
    j300 = jobs.set_index("job_id").loc[300]
    assert j300["commit_sha"] == "ccc"
    assert j300["parent_sha"] == "aaa"
    assert (j300["lines_added"], j300["lines_deleted"]) == (15, 3)  # summed over aaa and ccc

    # a commit missing from diffs stays neutral, and parent_sha stays None (not NaN)
    j100 = jobs.set_index("job_id").loc[100]
    assert j100["lines_added"] == 0
    assert j100["parent_sha"] is None


def test_duplicate_test_rows_are_folded(raw):
    _, runs = build_tables(raw, "Demo", built(raw))
    a = runs[(runs["job_id"] == 100) & (runs["test_id"] == "pkg.A")]
    assert len(a) == 1  # one row per (job, test)
    assert a["duration_s"].item() == pytest.approx(1.0)  # 0.4 + 0.6
    assert a["methods_run"].item() == 5  # 4 + 1

    # the negative duration is clamped, not dropped
    b = runs[(runs["job_id"] == 100) & (runs["test_id"] == "pkg.B")]
    assert b["duration_s"].item() == pytest.approx(0.01)
    assert bool(b["skipped"].item()) is True  # skipped 2 >= count 2


def test_infer_builds_splits_on_gap_and_on_different_commits():
    same = frozenset({"a"})
    assert infer_builds({10: same, 11: same, 12: frozenset({"b"}), 40: frozenset({"b"})}, max_gap=10) == {
        10: 10,
        11: 10,
        12: 12,  # different commits -> new build
        40: 40,  # same commits as 12 but 28 ids later -> new build
    }


def test_inferred_builds_against_travis_build_ids(raw):
    jobs, _ = build_tables(raw, "Demo", built(raw))
    inferred = dict(zip(jobs["job_id"], jobs["build_id"], strict=True))
    real = read_baseline_builds(raw / FOLDER)
    assert compare_builds(inferred, real) == {"agreement": 1.0, "split_builds": 0, "merged_builds": 0}

    two_real = pd.DataFrame({"job_id": [300, 301], "build_id": [299, 300]})
    assert compare_builds(inferred, two_real) == {"agreement": 0.0, "split_builds": 0, "merged_builds": 1}

    one_real = pd.DataFrame({"job_id": [100, 300], "build_id": [99, 99]})  # we split one Travis build
    assert compare_builds(inferred, one_real) == {"agreement": 0.0, "split_builds": 1, "merged_builds": 0}


def test_published_orders_are_read_in_position_order(raw):
    folder = raw / FOLDER
    pd.DataFrame(
        {
            "travisJobId": [300, 300, 300, 100, 100],
            "testName": ["pkg.A", "pkg.B", "pkg.C", "pkg.B", "pkg.A"],
            "index": [2, 0, 1, 0, 1],
        }
    ).to_csv(folder / "baseline" / "Demo@recently-failed.csv", index=False)
    orders = read_published_orders(folder, "recently-failed")
    assert orders == {100: ["pkg.B", "pkg.A"], 300: ["pkg.B", "pkg.C", "pkg.A"]}
    with pytest.raises(FileNotFoundError):
        read_published_orders(folder, "matrix-naive")
    with pytest.raises(ValueError):
        read_published_orders(folder, "made-up")
