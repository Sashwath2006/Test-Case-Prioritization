"""The pytest plugin and ``tcp observe`` must both use the history's test-id level.

The level is stored in ``.tcp/config.yaml`` (``class`` by default). Each test runs
an inner pytest in a subprocess with plugin autoloading off and the plugin passed
with ``-p``, so the result does not depend on how ``tcp`` is installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tcp.integrations.cli import main
from tcp.integrations.oss_state import OSSState

PLUGIN = "tcp.integrations.runners.pytest_plugin"

SUITE = {
    "test_a.py": "class TestA:\n    def test_1(self):\n        pass\n\n    def test_2(self):\n        pass\n",
    "test_b.py": "class TestB:\n    def test_1(self):\n        pass\n\n    def test_2(self):\n        pass\n",
}
METHOD_IDS = [
    "test_a.py::TestA::test_1",
    "test_a.py::TestA::test_2",
    "test_b.py::TestB::test_1",
    "test_b.py::TestB::test_2",
]


def _write_suite(tmp_path: Path) -> Path:
    suite = tmp_path / "suite"
    suite.mkdir()
    for name, body in SUITE.items():
        (suite / name).write_text(body)
    return suite


def _report_log(path: Path, failing: set[str]) -> Path:
    events = [
        {
            "$report_type": "TestReport",
            "nodeid": nodeid,
            "when": "call",
            "outcome": "failed" if nodeid in failing else "passed",
            "duration": 0.5,
        }
        for nodeid in METHOD_IDS
    ]
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def _observe(tmp_path: Path, hist: Path, runs: int, failing: set[str]) -> None:
    for k in range(runs):
        log = _report_log(tmp_path / f"run{k}.jsonl", failing)
        argv = ["observe", "--reports", str(log), "--format", "pytest-json"]
        assert main([*argv, "--history-dir", str(hist), "--commit", f"c{k}"]) == 0


def _run_pytest(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    env.pop("PYTEST_ADDOPTS", None)
    cmd = [sys.executable, "-m", "pytest", "-p", PLUGIN, "-p", "no:cacheprovider", f"--rootdir={cwd}", *args]
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _collected(result: subprocess.CompletedProcess[str]) -> list[str]:
    assert result.returncode == 0, result.stdout + result.stderr
    return [line.strip() for line in result.stdout.splitlines() if "::" in line]


def test_plugin_reorders_by_class_level_history_from_tcp_observe(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path)
    hist = tmp_path / "hist"
    OSSState.init(hist)
    _observe(tmp_path, hist, runs=3, failing={"test_b.py::TestB::test_1"})

    result = _run_pytest(suite, "--tcp", "--tcp-history", str(hist), "--collect-only", "-q")

    assert _collected(result) == [
        "test_b.py::TestB::test_1",
        "test_b.py::TestB::test_2",
        "test_a.py::TestA::test_1",
        "test_a.py::TestA::test_2",
    ]


def test_plugin_reorders_by_method_level_history(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path)
    hist = tmp_path / "hist"
    OSSState.init(hist, test_id_level="method")
    _observe(tmp_path, hist, runs=3, failing={"test_b.py::TestB::test_2"})

    result = _run_pytest(suite, "--tcp", "--tcp-history", str(hist), "--collect-only", "-q")

    order = _collected(result)
    assert order[0] == "test_b.py::TestB::test_2"
    assert sorted(order) == METHOD_IDS


def test_plugin_observe_stores_ids_at_history_level(tmp_path: Path) -> None:
    suite = _write_suite(tmp_path)
    hist = tmp_path / "hist"
    OSSState.init(hist)

    result = _run_pytest(suite, "--tcp-observe", "--tcp-history", str(hist), "-q")

    assert result.returncode == 0, result.stdout + result.stderr
    state = OSSState.load(hist)
    assert state.n_builds == 1
    assert sorted(state._runs["test_id"]) == ["test_a.py::TestA", "test_b.py::TestB"]


def test_cli_observe_honours_method_level_history(tmp_path: Path) -> None:
    hist = tmp_path / "hist"
    assert main(["init", "--history-dir", str(hist), "--test-id-level", "method"]) == 0

    _observe(tmp_path, hist, runs=1, failing=set())

    assert sorted(OSSState.load(hist)._runs["test_id"]) == METHOD_IDS
