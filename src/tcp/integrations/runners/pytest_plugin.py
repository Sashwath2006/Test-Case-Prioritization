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
        from tcp.integrations.oss_state import OSSState, get_git_info
    except ImportError:
        return  # tcp not installed

    state = OSSState.load(history_dir)
    if state.n_builds == 0:
        return  # empty history — first run

    # Build the test-id list from collected items
    # Use pytest's nodeid as the test_id — consistent with pytest_json adapter
    test_ids = [item.nodeid for item in items]

    # Optionally auto-detect git info
    commit_sha = ""
    changed_files: list[str] | None = None
    if config.getoption("--tcp-auto-git"):
        git_info = get_git_info()
        commit_sha = git_info.get("commit_sha", "")
        changed_files = git_info.get("changed_files")

    ranked_ids = state.rank(test_ids, commit_sha=commit_sha, changed_files=changed_files)

    # Build a map nodeid → item (duplicates kept by first occurrence)
    id_to_item: dict[str, pytest.Item] = {}
    for item in items:
        id_to_item.setdefault(item.nodeid, item)

    reordered: list[pytest.Item] = []
    seen: set[str] = set()
    for tid in ranked_ids:
        if tid in id_to_item and tid not in seen:
            reordered.append(id_to_item[tid])
            seen.add(tid)

    # Append any items that weren't in ranked_ids (shouldn't happen, but be safe)
    for item in items:
        if item.nodeid not in seen:
            reordered.append(item)

    items[:] = reordered


# ---------------------------------------------------------------------------
# Post-session hook — auto-observe
# ---------------------------------------------------------------------------

_session_results: list[dict] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:  # type: ignore[name-defined]
    """Collect per-test call results for auto-observe."""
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
    if not session.config.getoption("--tcp-observe"):
        return
    if not _session_results:
        return

    history_dir = Path(session.config.getoption("--tcp-history"))
    try:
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
        _session_results,
        commit_sha=commit_sha,
        changed_files=changed_files,
    )
    state.save()
    _session_results.clear()
