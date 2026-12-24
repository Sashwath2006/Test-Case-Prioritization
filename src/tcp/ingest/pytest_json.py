"""pytest report-log adapter: parse ``pytest --report-log <file>`` JSONL into the common schema.

Usage
-----
::

    # Collect test results with:
    #   pytest --report-log=test-results.jsonl

    from tcp.ingest.pytest_json import parse_report_log

    records = parse_report_log("test-results.jsonl")
    # → same list[dict] format as junit_xml.parse_report_dir
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from tcp.core.schema import MIN_DURATION_S
from tcp.ingest.junit_xml import aggregate_by_test_id

TestIdLevel = Literal["class", "method"]


def _nodeid_to_class(nodeid: str) -> str:
    """Convert a pytest nodeid to a class-level test_id.

    Examples::

        "tests/test_foo.py::TestBar::test_baz" → "tests/test_foo.py::TestBar"
        "tests/test_foo.py::test_baz"           → "tests/test_foo.py"
        "test_foo.py"                            → "test_foo.py"
    """
    # Parametrized: "tests/test_foo.py::test_bar[x]" → strip [...]
    nodeid = nodeid.split("[")[0]

    parts = nodeid.rsplit("::", 1)
    if len(parts) == 1:
        return nodeid  # bare module path, no "::"

    left, _right = parts
    # "tests/test_foo.py::TestClass" → left ends at the class; keep it
    # "tests/test_foo.py::test_function" → left = module file; keep it
    return left


def nodeid_to_test_id(nodeid: str, level: TestIdLevel = "class") -> str:
    """Map a pytest nodeid to the history's test_id at ``level``."""
    return _nodeid_to_class(nodeid) if level == "class" else nodeid


def records_at_level(records: list[dict], level: TestIdLevel = "class") -> list[dict]:
    """Map method-level records (``test_id`` = pytest nodeid) to ``level``.

    Durations are floored at ``MIN_DURATION_S``; at class level the records of one
    class (or module) are aggregated. ``parse_report_log`` and the pytest plugin both
    use this, so the plugin's ids match the ids ``tcp observe`` stores.
    """
    mapped = [
        {
            **rec,
            "test_id": nodeid_to_test_id(rec["test_id"], level),
            "duration_s": max(rec["duration_s"], MIN_DURATION_S),
        }
        for rec in records
    ]
    return aggregate_by_test_id(mapped) if level == "class" else mapped


def parse_report_log(
    path: Path | str,
    *,
    level: TestIdLevel = "class",
) -> list[dict]:
    """Parse a ``pytest --report-log`` JSONL file into raw test records.

    pytest emits one JSON object per line during the run:

    .. code-block:: json

        {"$report_type": "TestReport", "nodeid": "tests/test_foo.py::TestBar::test_baz",
         "when": "call", "outcome": "passed", "duration": 0.001}

    Only ``when="call"`` events are used — these capture the actual test outcome.
    ``"setup"`` and ``"teardown"`` phases are skipped.

    Args:
        path: Path to the JSONL report-log file.
        level: ``"class"`` aggregates by module/class (matches the thesis
               class-level granularity); ``"method"`` keeps the full nodeid.

    Returns:
        List of test record dicts with keys:
        ``test_id``, ``failed``, ``skipped``, ``duration_s``, ``methods_run``.
        When ``level="class"`` the records are aggregated.
    """
    path = Path(path)
    raw_records: list[dict] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            if obj.get("$report_type") != "TestReport":
                continue
            if obj.get("when") != "call":
                continue

            nodeid: str = obj.get("nodeid", "")
            outcome: str = obj.get("outcome", "passed")
            duration: float = float(obj.get("duration", 0.0))

            failed = outcome == "failed"
            skipped = outcome == "skipped"

            raw_records.append(
                {
                    "test_id": nodeid,
                    "failed": failed,
                    "skipped": skipped,
                    "duration_s": duration,
                    "methods_run": 0 if skipped else 1,
                }
            )

    return records_at_level(raw_records, level)
