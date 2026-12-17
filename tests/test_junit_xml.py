"""Tests for the JUnit XML ingest adapter."""

from __future__ import annotations

from pathlib import Path

import pytest

from tcp.ingest.junit_xml import (
    aggregate_by_test_id,
    parse_report_dir,
    records_to_dataframes,
)

# ---------------------------------------------------------------------------
# Fixtures: synthetic XML files
# ---------------------------------------------------------------------------

SUREFIRE_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="com.example.FooTest" tests="3" failures="1" errors="0" time="4.5">
  <testcase classname="com.example.FooTest" name="testA" time="1.0"/>
  <testcase classname="com.example.FooTest" name="testB" time="2.0">
    <failure message="AssertionError">Expected true but was false</failure>
  </testcase>
  <testcase classname="com.example.FooTest" name="testC" time="1.5">
    <skipped/>
  </testcase>
</testsuite>
"""

PYTEST_JUNIT_XML = """\
<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4" errors="0" failures="1" skipped="1" time="0.08">
    <testcase classname="tests.test_bar.TestBar" name="test_pass" time="0.01"/>
    <testcase classname="tests.test_bar.TestBar" name="test_fail" time="0.02">
      <failure>FAILED tests/test_bar.py::TestBar::test_fail</failure>
    </testcase>
    <testcase classname="tests.test_bar.TestBar" name="test_skip" time="0.00">
      <skipped/>
    </testcase>
    <testcase classname="tests.test_baz" name="test_standalone" time="0.05"/>
  </testsuite>
</testsuites>
"""

MULTI_SUITE_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="SuiteA" tests="2" failures="0" time="1.0">
    <testcase classname="com.example.Alpha" name="testOne" time="0.4"/>
    <testcase classname="com.example.Alpha" name="testTwo" time="0.6"/>
  </testsuite>
  <testsuite name="SuiteB" tests="1" failures="1" time="0.5">
    <testcase classname="com.example.Beta" name="testX" time="0.5">
      <failure>boom</failure>
    </testcase>
  </testsuite>
</testsuites>
"""


@pytest.fixture
def surefire_dir(tmp_path: Path) -> Path:
    (tmp_path / "TEST-FooTest.xml").write_text(SUREFIRE_XML)
    return tmp_path


@pytest.fixture
def pytest_junit_dir(tmp_path: Path) -> Path:
    (tmp_path / "junit.xml").write_text(PYTEST_JUNIT_XML)
    return tmp_path


@pytest.fixture
def multi_suite_dir(tmp_path: Path) -> Path:
    (tmp_path / "multi.xml").write_text(MULTI_SUITE_XML)
    return tmp_path


# ---------------------------------------------------------------------------
# parse_report_dir — class level
# ---------------------------------------------------------------------------


def test_surefire_class_level(surefire_dir: Path) -> None:
    records = parse_report_dir(surefire_dir)
    assert len(records) == 1  # one class
    r = records[0]
    assert r["test_id"] == "com.example.FooTest"
    assert r["failed"] is True  # testB failed
    assert r["skipped"] is False  # testA ran
    assert r["methods_run"] == 2  # testA + testB (testC skipped)
    assert r["duration_s"] == pytest.approx(4.5, abs=0.01)


def test_pytest_junit_class_level(pytest_junit_dir: Path) -> None:
    records = parse_report_dir(pytest_junit_dir)
    ids = {r["test_id"] for r in records}
    assert "tests.test_bar.TestBar" in ids
    assert "tests.test_baz" in ids

    bar = next(r for r in records if r["test_id"] == "tests.test_bar.TestBar")
    assert bar["failed"] is True
    assert bar["methods_run"] == 2  # pass + fail (skip excluded)


def test_multi_suite_aggregation(multi_suite_dir: Path) -> None:
    records = parse_report_dir(multi_suite_dir)
    ids = {r["test_id"] for r in records}
    assert "com.example.Alpha" in ids
    assert "com.example.Beta" in ids

    alpha = next(r for r in records if r["test_id"] == "com.example.Alpha")
    assert alpha["failed"] is False
    assert alpha["methods_run"] == 2

    beta = next(r for r in records if r["test_id"] == "com.example.Beta")
    assert beta["failed"] is True


# ---------------------------------------------------------------------------
# parse_report_dir — method level
# ---------------------------------------------------------------------------


def test_surefire_method_level(surefire_dir: Path) -> None:
    records = parse_report_dir(surefire_dir, level="method")
    # should have 3 methods (not aggregated)
    assert len(records) == 3
    ids = {r["test_id"] for r in records}
    assert "com.example.FooTest::testA" in ids
    assert "com.example.FooTest::testB" in ids
    assert "com.example.FooTest::testC" in ids
    fail_rec = next(r for r in records if "testB" in r["test_id"])
    assert fail_rec["failed"] is True


# ---------------------------------------------------------------------------
# Empty / missing / corrupt file handling
# ---------------------------------------------------------------------------


def test_empty_dir_returns_empty(tmp_path: Path) -> None:
    records = parse_report_dir(tmp_path)
    assert records == []


def test_corrupt_xml_skipped(tmp_path: Path) -> None:
    (tmp_path / "bad.xml").write_text("<<not valid xml>>")
    records = parse_report_dir(tmp_path)
    assert records == []


def test_missing_classname_fallback(tmp_path: Path) -> None:
    xml = """\
    <testsuite name="suite" tests="1">
      <testcase name="myTest" time="1.0"/>
    </testsuite>"""
    (tmp_path / "t.xml").write_text(xml)
    records = parse_report_dir(tmp_path)
    assert len(records) == 1
    assert records[0]["test_id"] == "myTest"


# ---------------------------------------------------------------------------
# records_to_dataframes — schema compliance
# ---------------------------------------------------------------------------


def test_records_to_dataframes_schema(surefire_dir: Path) -> None:
    from tcp.core.schema import validate_pair

    records = parse_report_dir(surefire_dir)
    jobs_df, runs_df = records_to_dataframes(
        records,
        project="test-proj",
        job_id=1,
        build_id=1,
        build_seq=0,
        seq=0,
        commit_sha="abc123",
        changed_files=["src/Foo.java"],
    )
    assert len(jobs_df) == 1
    assert len(runs_df) == len(records)
    validate_pair(jobs_df, runs_df)  # must not raise


def test_records_to_dataframes_empty() -> None:
    jobs_df, runs_df = records_to_dataframes(
        [],
        project="p",
        job_id=1,
        build_id=1,
        build_seq=0,
        seq=0,
    )
    assert jobs_df.empty
    assert runs_df.empty


# ---------------------------------------------------------------------------
# aggregate_by_test_id
# ---------------------------------------------------------------------------


def test_aggregate_sums_durations() -> None:
    records = [
        {"test_id": "A", "failed": False, "skipped": False, "duration_s": 1.0, "methods_run": 1},
        {"test_id": "A", "failed": False, "skipped": False, "duration_s": 2.0, "methods_run": 1},
        {"test_id": "B", "failed": True, "skipped": False, "duration_s": 0.5, "methods_run": 1},
    ]
    agg = aggregate_by_test_id(records)
    a = next(r for r in agg if r["test_id"] == "A")
    assert a["duration_s"] == pytest.approx(3.0)
    assert a["methods_run"] == 2
    assert a["failed"] is False

    b = next(r for r in agg if r["test_id"] == "B")
    assert b["failed"] is True


def test_aggregate_any_failure_propagates() -> None:
    records = [
        {"test_id": "X", "failed": False, "skipped": False, "duration_s": 1.0, "methods_run": 1},
        {"test_id": "X", "failed": True, "skipped": False, "duration_s": 1.0, "methods_run": 1},
    ]
    agg = aggregate_by_test_id(records)
    assert agg[0]["failed"] is True
