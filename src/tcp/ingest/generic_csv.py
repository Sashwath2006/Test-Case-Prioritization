"""Generic CSV adapter: "bring your own CSV" for any CI system or custom log format.

Usage
-----
::

    from tcp.ingest.generic_csv import parse_csv

    # Minimal CSV: test_id, failed
    # Optional: duration_s, skipped, methods_run
    records = parse_csv(
        "my-results.csv",
        test_id_col="name",
        failed_col="result",
        duration_col="time_seconds",
    )

CSV format example::

    name,result,time_seconds
    com.example.FooTest,false,1.23
    com.example.BarTest,true,0.45

The ``failed`` column is interpreted as:
- Python booleans: ``True`` / ``False``
- Integers: ``1`` = failed, ``0`` = passed
- Strings: ``"true"`` / ``"false"`` / ``"passed"`` / ``"failed"`` / ``"error"`` (case-insensitive)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tcp.core.schema import MIN_DURATION_S


def _coerce_bool(val: object) -> bool:
    """Flexibly interpret a CSV cell as a boolean failure flag."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "failed", "failure", "error"):
        return True
    if s in ("false", "0", "passed", "pass", "ok", "skipped"):
        return False
    # Default: non-empty non-zero string → True
    return bool(s)


def parse_csv(
    path: Path | str,
    *,
    test_id_col: str = "test_id",
    failed_col: str = "failed",
    duration_col: str = "duration_s",
    skipped_col: str | None = None,
    methods_col: str | None = None,
    delimiter: str = ",",
) -> list[dict]:
    """Parse a generic CSV file of test results into raw test records.

    Required columns: ``test_id_col``, ``failed_col``.
    Optional columns: ``duration_col``, ``skipped_col``, ``methods_col``.

    Args:
        path: Path to the CSV file.
        test_id_col: Column name for the test identifier (default: ``"test_id"``).
        failed_col: Column name for the failure flag (default: ``"failed"``).
        duration_col: Column name for execution duration in seconds
                      (default: ``"duration_s"``; falls back to
                      :data:`~tcp.core.schema.MIN_DURATION_S` if absent).
        skipped_col: Optional column name for skip flag.
        methods_col: Optional column name for method count.
        delimiter: CSV delimiter (default: ``","``).

    Returns:
        List of test record dicts with keys:
        ``test_id``, ``failed``, ``skipped``, ``duration_s``, ``methods_run``.

    Raises:
        ValueError: If ``test_id_col`` or ``failed_col`` are missing from the CSV.
    """
    df = pd.read_csv(path, delimiter=delimiter)

    missing = [c for c in (test_id_col, failed_col) if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s) {missing}; found columns: {list(df.columns)}")

    records: list[dict] = []
    for _, row in df.iterrows():
        duration = float(row[duration_col]) if duration_col in df.columns else MIN_DURATION_S
        skipped = _coerce_bool(row[skipped_col]) if skipped_col and skipped_col in df.columns else False
        methods = (
            int(row[methods_col]) if methods_col and methods_col in df.columns else (0 if skipped else 1)
        )

        records.append(
            {
                "test_id": str(row[test_id_col]),
                "failed": _coerce_bool(row[failed_col]),
                "skipped": skipped,
                "duration_s": max(duration, MIN_DURATION_S),
                "methods_run": methods,
            }
        )

    return records
