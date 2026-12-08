import pandas as pd
import pytest

from tcp.core.schema import SchemaError, validate_pair


def good_tables():
    jobs = pd.DataFrame(
        {
            "project": ["p", "p"],
            "job_id": [10, 11],
            "build_id": [10, 11],
            "build_seq": [0, 1],
            "seq": [0, 1],
            "commit_sha": ["a" * 40, "b" * 40],
            "commit_shas": [["a" * 40], ["b" * 40]],
            "parent_sha": [None, "a" * 40],
            "changed_files": [["src/Foo.java"], ["src/Bar.java", "pom.xml"]],
            "lines_added": [3, 10],
            "lines_deleted": [0, 2],
            "n_tests": [2, 2],
            "has_failure": [False, True],
            "is_offender": [False, True],
            "is_pr": [False, False],
        }
    )
    runs = pd.DataFrame(
        {
            "job_id": [10, 10, 11, 11],
            "test_id": ["FooTest", "BarTest"] * 2,
            "orig_index": [0, 1, 0, 1],
            "methods_run": [4, 2, 4, 2],
            "failed": [False, False, False, True],
            "skipped": [False] * 4,
            "duration_s": [0.5, 1.2, 0.01, 1.3],
        }
    )
    return jobs, runs


def test_valid_tables_pass():
    validate_pair(*good_tables())


def test_missing_column():
    jobs, runs = good_tables()
    with pytest.raises(SchemaError, match="missing"):
        validate_pair(jobs.drop(columns="seq"), runs)


def test_seq_ties_rejected():
    jobs, runs = good_tables()
    jobs["seq"] = [0, 0]
    with pytest.raises(SchemaError, match="seq"):
        validate_pair(jobs, runs)


def test_orphan_job_rejected():
    jobs, runs = good_tables()
    runs.loc[0, "job_id"] = 99
    with pytest.raises(SchemaError, match="not in jobs"):
        validate_pair(jobs, runs)


def test_duration_floor_enforced():
    jobs, runs = good_tables()
    runs.loc[0, "duration_s"] = 0.0
    with pytest.raises(SchemaError, match="duration"):
        validate_pair(jobs, runs)


def test_build_seq_must_follow_job_order():
    jobs, runs = good_tables()
    jobs["build_seq"] = [1, 0]
    jobs["build_id"] = [11, 10]
    with pytest.raises(SchemaError, match="build_seq"):
        validate_pair(jobs, runs)


def test_one_build_has_one_build_seq():
    jobs, runs = good_tables()
    jobs["build_id"] = [10, 10]
    with pytest.raises(SchemaError, match="build_id"):
        validate_pair(jobs, runs)
