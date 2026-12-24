"""pytest plugin for TCP — reorders collected tests using accumulated CI history.

Install
-------
When ``tcp`` is installed the plugin is auto-registered via the ``pytest11``
entry-point.  Add these options to any pytest invocation (or ``pytest.ini``):

.. code-block:: ini

    # pytest.ini or pyproject.toml [tool.pytest.ini_options]
    addopts = --tcp --tcp-history .tcp/

Command-line options
--------------------
``--tcp``
    Enable TCP ordering (default: disabled; pure opt-in).
``--tcp-history DIR``
    Directory containing the TCP history (default: ``.tcp/``).
    If the directory does not exist or has no history the tests run in
    original collected order — safe for first runs.
``--tcp-observe``
    After the test session completes, automatically ingest the results
    into the history.  Requires a writable ``--tcp-history`` directory.

Usage in GitHub Actions
-----------------------
.. code-block:: yaml

    - run: pytest --tcp --tcp-history .tcp/ --report-log test-results.jsonl
    - run: tcp observe --reports test-results.jsonl --format pytest-json --history-dir .tcp/
"""

from __future__ import annotations

from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Option registration
# ---------------------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:  # type: ignore[name-defined]
    group = parser.getgroup("tcp", "TCP: cost-aware test-case prioritization")
    group.addoption(
        "--tcp",
        action="store_true",
        default=False,
        help="Enable TCP test ordering (default: disabled).",
    )
    group.addoption(
        "--tcp-history",
        metavar="DIR",
        default=".tcp/",
        help="TCP history directory (default: .tcp/).",
    )
    group.addoption(
        "--tcp-observe",
        action="store_true",
        default=False,
        help="Ingest this run's results into the history after the session ends.",
    )
    group.addoption(
        "--tcp-auto-git",
        action="store_true",
        default=False,
        help="Auto-detect commit SHA and changed files from git for the change signal.",
    )


# ---------------------------------------------------------------------------
# Collection hook — reorder items
# ---------------------------------------------------------------------------


def pytest_collection_modifyitems(  # type: ignore[name-defined]
    session: pytest.Session,
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    if not config.getoption("--tcp"):
        return
    if not items:
        return

    history_dir = Path(config.getoption("--tcp-history"))
    if not history_dir.exists():
        # No history yet — first run, preserve original order
        return

    try:
        from tcp.ingest.pytest_json import nodeid_to_test_id
        from tcp.integrations.oss_state import OSSState, get_git_info
    except ImportError:
        return  # tcp not installed

    state = OSSState.load(history_dir)
    if state.n_builds == 0:
        return  # empty history — first run

    # Group the collected items under the history's test ids, using the same mapping
    # as `tcp observe --format pytest-json`: one group per class (or module) at the
    # default class level, one per test at method level.
    level = state.config.test_id_level
    groups: dict[str, list[pytest.Item]] = {}
    for item in items:
        groups.setdefault(nodeid_to_test_id(item.nodeid, level), []).append(item)

    # Optionally auto-detect git info
    commit_sha = ""
    changed_files: list[str] | None = None
    if config.getoption("--tcp-auto-git"):
        git_info = get_git_info()
        commit_sha = git_info.get("commit_sha", "")
        changed_files = git_info.get("changed_files")

    ranked_ids = state.rank(list(groups), commit_sha=commit_sha, changed_files=changed_files)

    # Ranked groups first, each keeping its collected order; then any group that
    # rank() did not return (shouldn't happen, but be safe).
    reordered: list[pytest.Item] = []
    for tid in ranked_ids:
        reordered.extend(groups.pop(tid, []))
    for rest in groups.values():
        reordered.extend(rest)

    items[:] = reordered


# ---------------------------------------------------------------------------
# Post-session hook — auto-observe
# ---------------------------------------------------------------------------

_session_results: list[dict] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:  # type: ignore[name-defined]
    """Collect per-test call results (keyed by nodeid) for auto-observe."""
    if report.when != "call":
        return
    _session_results.append(
        {
            "test_id": report.nodeid,
            "failed": report.failed,
            "skipped": report.skipped,
            "duration_s": float(report.duration),
            "methods_run": 0 if report.skipped else 1,
        }
    )


def pytest_sessionfinish(  # type: ignore[name-defined]
    session: pytest.Session, exitstatus: int
) -> None:
    results = list(_session_results)
    _session_results.clear()  # also when not observing, so results never pile up
    if not session.config.getoption("--tcp-observe"):
        return
    if not results:
        return

    history_dir = Path(session.config.getoption("--tcp-history"))
    try:
        from tcp.ingest.pytest_json import records_at_level
        from tcp.integrations.oss_state import OSSState, get_git_info
    except ImportError:
        return

    commit_sha = ""
    changed_files: list[str] | None = None
    if session.config.getoption("--tcp-auto-git"):
        git_info = get_git_info()
        commit_sha = git_info.get("commit_sha", "")
        changed_files = git_info.get("changed_files")

    state = OSSState.load(history_dir)
    state.observe(
        records_at_level(results, state.config.test_id_level),  # type: ignore[arg-type]
        commit_sha=commit_sha,
        changed_files=changed_files,
    )
    state.save()
