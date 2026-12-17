"""JUnit XML adapter: parse JUnit/Surefire/Failsafe/pytest XML reports into the common schema.

Handles:
- Maven Surefire / Gradle Test: ``<testsuite>`` and ``<testsuites>`` roots
- pytest ``--junit-xml`` output
- Jest JUnit reporter
- Any XML conforming to the JUnit XML schema

Test-id granularity
-------------------
- ``"class"`` (default): all methods in a class → one ``test_id = classname``
- ``"method"``: one ``test_id`` per method = ``classname::methodname``

Usage
-----
::

    from tcp.ingest.junit_xml import parse_report_dir, records_to_dataframes

    records = parse_report_dir("./test-reports/")
    jobs_df, runs_df = records_to_dataframes(
        records,
        project="my-project",
        job_id=42,
        build_id=42,
        build_seq=5,
        seq=5,
        commit_sha="abc123",
        changed_files=["src/Foo.java"],
    )
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

import pandas as pd

from tcp.core.schema import MIN_DURATION_S

TestIdLevel = Literal["class", "method"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_testcase(tc: ET.Element, *, level: TestIdLevel) -> dict:
    """Extract one ``<testcase>`` element into a raw record."""
    classname = (tc.get("classname") or "").strip()
    name = (tc.get("name") or "unknown").strip()
    time_s = float(tc.get("time") or "0") if tc.get("time") else 0.0

    test_id = (f"{classname}::{name}" if classname else name) if level == "method" else classname or name

    failed = tc.find("failure") is not None or tc.find("error") is not None
    skipped = tc.find("skipped") is not None

    return {
        "test_id": test_id,
        "failed": failed,
        "skipped": skipped,
        "duration_s": max(time_s, MIN_DURATION_S),
        "methods_run": 0 if skipped else 1,
    }


def _parse_xml_file(path: Path, *, level: TestIdLevel) -> list[dict]:
    """Parse one JUnit XML file into raw testcase records."""
    try:
        tree = ET.parse(path)
    except ET.ParseError:
        return []
    root = tree.getroot()

    suites: list[ET.Element] = []
    if root.tag == "testsuites":
        suites = list(root.iter("testsuite"))
    elif root.tag == "testsuite":
        suites = [root] + [e for e in root.iter("testsuite") if e is not root]
    else:
        suites = list(root.iter("testsuite"))

    records: list[dict] = []
    for suite in suites:
        for tc in suite.findall("testcase"):
            records.append(_parse_testcase(tc, level=level))
    return records


def aggregate_by_test_id(records: list[dict]) -> list[dict]:
    """Aggregate multiple testcase rows sharing the same ``test_id`` into one row.

    - ``failed``    → any failed method in the class
    - ``skipped``   → all methods skipped
    - ``duration_s`` → sum of method durations
    - ``methods_run`` → count of non-skipped methods
    """
    agg: dict[str, dict] = {}
    for rec in records:
        tid = rec["test_id"]
        if tid not in agg:
            agg[tid] = {
                "test_id": tid,
                "failed": False,
                "skipped": True,
                "duration_s": 0.0,
                "methods_run": 0,
            }
        entry = agg[tid]
        entry["failed"] = entry["failed"] or rec["failed"]
        if not rec["skipped"]:
            entry["skipped"] = False
        entry["methods_run"] += rec.get("methods_run", 0)
        entry["duration_s"] += rec["duration_s"]

    result = list(agg.values())
    for r in result:
        r["duration_s"] = max(r["duration_s"], MIN_DURATION_S)
        if r["methods_run"] == 0:
            r["methods_run"] = 1  # all skipped → still counts as 1
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_report_dir(
    directory: Path | str,
    *,
    level: TestIdLevel = "class",
    glob: str = "**/*.xml",
) -> list[dict]:
    """Parse all JUnit XML files in ``directory`` into raw test records.

    Args:
        directory: Directory containing JUnit XML report files.
        level: Test-id granularity — ``"class"`` aggregates all methods of a
               class; ``"method"`` gives one id per test method.
        glob: Glob pattern for XML files relative to ``directory``.

    Returns:
        List of test record dicts with keys:
        ``test_id``, ``failed``, ``skipped``, ``duration_s``, ``methods_run``.
        When ``level="class"`` the records are aggregated by class.
    """
    directory = Path(directory)
    xml_files = sorted(directory.glob(glob))
    if not xml_files:
        return []

    all_records: list[dict] = []
    for f in xml_files:
        all_records.extend(_parse_xml_file(f, level=level))

    if level == "class":
        return aggregate_by_test_id(all_records)
    return all_records


def parse_report_file(
    path: Path | str,
    *,
    level: TestIdLevel = "class",
) -> list[dict]:
    """Parse a single JUnit XML file into raw test records."""
    path = Path(path)
    records = _parse_xml_file(path, level=level)
    if level == "class":
        return aggregate_by_test_id(records)
    return records


def records_to_dataframes(
    records: list[dict],
    *,
    project: str,
    job_id: int,
    build_id: int,
    build_seq: int,
    seq: int,
    commit_sha: str = "",
    parent_sha: str | None = None,
    changed_files: list[str] | None = None,
    lines_added: int = 0,
    lines_deleted: int = 0,
    is_pr: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert test records into ``(jobs, test_runs)`` DataFrames matching the common schema.

    Args:
        records: Output of :func:`parse_report_dir` or :func:`parse_report_file`.
        project: Project name string.
        job_id: Unique integer job identifier.
        build_id: Build group identifier (concurrent jobs share a ``build_id``).
        build_seq: Time-ordered build position (0-indexed).
        seq: Time-ordered job position (0-indexed, unique across all jobs).
        commit_sha: Git SHA of the tested commit (optional).
        parent_sha: Git SHA of the parent commit (optional).
        changed_files: Files changed in this commit (optional).
        lines_added: Lines added in this commit.
        lines_deleted: Lines deleted in this commit.
        is_pr: Whether this was a pull-request build.

    Returns:
        ``(jobs_df, runs_df)`` — both DataFrames are compatible with
        :func:`tcp.core.schema.validate_pair`.
    """
    if not records:
        return pd.DataFrame(), pd.DataFrame()

    has_failure = any(r["failed"] for r in records)
    effective_sha = commit_sha or f"build_{build_seq}"

    jobs_row = {
        "project": project,
        "job_id": job_id,
        "build_id": build_id,
        "build_seq": build_seq,
        "seq": seq,
        "commit_sha": effective_sha,
        "commit_shas": [effective_sha],
        "parent_sha": parent_sha,
        "changed_files": changed_files or [],
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "n_tests": len(records),
        "has_failure": has_failure,
        "is_offender": False,
        "is_pr": is_pr,
    }
    jobs_df = pd.DataFrame([jobs_row]).astype({"parent_sha": object})

    runs_rows = [
        {
            "job_id": job_id,
            "test_id": r["test_id"],
            "orig_index": k,
            "methods_run": int(r.get("methods_run", 1)),
            "failed": bool(r["failed"]),
            "skipped": bool(r["skipped"]),
            "duration_s": float(r["duration_s"]),
        }
        for k, r in enumerate(records)
    ]
    runs_df = pd.DataFrame(runs_rows)

    return jobs_df, runs_df
