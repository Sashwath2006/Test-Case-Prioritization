"""Tests for the OSSState, pytest_json, and generic_csv adapters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tcp.ingest.generic_csv import parse_csv
from tcp.ingest.pytest_json import parse_report_log
from tcp.integrations.oss_state import OSSConfig, OSSState

# ===========================================================================
# OSSState: basic lifecycle
# ===========================================================================


def _make_records(n: int = 5, fail_idx: int = 1) -> list[dict]:
    """Synthetic test records: `n` tests, one failing at `fail_idx`."""
    return [
        {
            "test_id": f"tests/test_mod.py::TestFoo::test_{k}",
            "failed": k == fail_idx,
            "skipped": False,
            "duration_s": float(k + 1),
            "methods_run": 1,
        }
        for k in range(n)
    ]


def test_init_creates_config(tmp_path: Path) -> None:
    state = OSSState.init(tmp_path / "hist", project="myproj")
    assert (tmp_path / "hist" / "config.yaml").exists()
    assert state.config.project == "myproj"


def test_load_nonexistent_returns_empty(tmp_path: Path) -> None:
    state = OSSState.load(tmp_path / "nonexistent")
    assert state.n_builds == 0
    assert state.n_tests_seen == 0


def test_observe_increments_builds(tmp_path: Path) -> None:
    state = OSSState.init(tmp_path / "h", project="p")
    state.observe(_make_records())
    assert state.n_builds == 1
    state.observe(_make_records())
    assert state.n_builds == 2


def test_save_and_reload(tmp_path: Path) -> None:
    hist = tmp_path / "hist"
    state = OSSState.init(hist, project="roundtrip")
    state.observe(_make_records(5, fail_idx=2))
    state.save()

    loaded = OSSState.load(hist)
    assert loaded.n_builds == 1
    assert loaded.n_tests_seen == 5
    assert loaded.config.project == "roundtrip"


def test_rank_empty_history_preserves_order(tmp_path: Path) -> None:
    state = OSSState.load(tmp_path / "empty")
    ids = ["T1", "T2", "T3"]
    ranked = state.rank(ids)
    assert ranked == ids


def test_rank_empty_input_returns_empty(tmp_path: Path) -> None:
    state = OSSState.init(tmp_path / "h", project="p")
    state.observe(_make_records())
    assert state.rank([]) == []


def test_rank_places_failing_test_first(tmp_path: Path) -> None:
    """After several builds where test_1 always fails, it should rank first."""
    state = OSSState.init(tmp_path / "h", project="p")
    # Observe 15 builds: test_1 fails every time, others always pass
    for _ in range(15):
        records = [
            {"test_id": f"T{k}", "failed": k == 1, "skipped": False, "duration_s": 1.0, "methods_run": 1}
            for k in range(5)
        ]
        state.observe(records)

    test_ids = [f"T{k}" for k in range(5)]
    ranked = state.rank(test_ids)
    assert ranked[0] == "T1", f"Expected T1 first, got {ranked}"


def test_rank_new_tests_appended_last(tmp_path: Path) -> None:
    """Tests not in history are ranked after known tests."""
    state = OSSState.init(tmp_path / "h", project="p")
    for _ in range(10):
        state.observe(_make_records(3, fail_idx=0))

    known_ids = ["tests/test_mod.py::TestFoo::test_0", "tests/test_mod.py::TestFoo::test_1"]
    new_id = "tests/test_new.py::brand_new_test"
    ranked = state.rank(known_ids + [new_id])

    # new test must come after at least one known test
    assert ranked.index(new_id) >= 1


# ===========================================================================
# OSSConfig serialisation
# ===========================================================================


def test_config_roundtrip() -> None:
    cfg = OSSConfig(project="x", alpha=2.0, beta=0.1, gamma=0.3, eps=0.01)
    cfg2 = OSSConfig.from_dict(cfg.to_dict())
    assert cfg2.project == "x"
    assert cfg2.alpha == pytest.approx(2.0)
    assert cfg2.beta == pytest.approx(0.1)
    assert cfg2.gamma == pytest.approx(0.3)
    assert cfg2.eps == pytest.approx(0.01)


# ===========================================================================
# pytest_json adapter
# ===========================================================================


def _make_pytest_jsonl(tmp_path: Path, results: list[tuple[str, str, float]]) -> Path:
    """Write a synthetic pytest --report-log JSONL file."""
    path = tmp_path / "report.jsonl"
    lines = [json.dumps({"$report_type": "SessionStart"})]
    for nodeid, outcome, duration in results:
        lines.append(
            json.dumps(
                {
                    "$report_type": "TestReport",
                    "nodeid": nodeid,
                    "when": "call",
                    "outcome": outcome,
                    "duration": duration,
                }
            )
        )
    lines.append(json.dumps({"$report_type": "SessionFinish", "exitstatus": 0}))
    path.write_text("\n".join(lines))
    return path


def test_pytest_json_basic(tmp_path: Path) -> None:
    path = _make_pytest_jsonl(
        tmp_path,
        [
            ("tests/test_foo.py::TestBar::test_a", "passed", 0.1),
            ("tests/test_foo.py::TestBar::test_b", "failed", 0.2),
            ("tests/test_baz.py::test_x", "passed", 0.05),
        ],
    )
    records = parse_report_log(path)
    # class-level: "tests/test_foo.py::TestBar" and "tests/test_baz.py"
    ids = {r["test_id"] for r in records}
    assert "tests/test_foo.py::TestBar" in ids
    assert "tests/test_baz.py" in ids


def test_pytest_json_aggregates_failure(tmp_path: Path) -> None:
    path = _make_pytest_jsonl(
        tmp_path,
        [
            ("tests/test_foo.py::TestBar::test_a", "passed", 0.1),
            ("tests/test_foo.py::TestBar::test_b", "failed", 0.2),
        ],
    )
    records = parse_report_log(path)
    bar = next(r for r in records if r["test_id"] == "tests/test_foo.py::TestBar")
    assert bar["failed"] is True
    assert bar["methods_run"] == 2


def test_pytest_json_method_level(tmp_path: Path) -> None:
    path = _make_pytest_jsonl(
        tmp_path,
        [
            ("tests/test_foo.py::TestBar::test_a", "passed", 0.1),
            ("tests/test_foo.py::TestBar::test_b", "failed", 0.2),
        ],
    )
    records = parse_report_log(path, level="method")
    assert len(records) == 2
    ids = {r["test_id"] for r in records}
    assert "tests/test_foo.py::TestBar::test_a" in ids
    assert "tests/test_foo.py::TestBar::test_b" in ids


def test_pytest_json_skipped(tmp_path: Path) -> None:
    path = _make_pytest_jsonl(
        tmp_path,
        [
            ("tests/test_foo.py::test_x", "skipped", 0.0),
        ],
    )
    records = parse_report_log(path)
    assert records[0]["skipped"] is True
    assert records[0]["failed"] is False


def test_pytest_json_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    records = parse_report_log(path)
    assert records == []


# ===========================================================================
# generic_csv adapter
# ===========================================================================


def _make_csv(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "results.csv"
    p.write_text(content)
    return p


def test_csv_basic(tmp_path: Path) -> None:
    p = _make_csv(tmp_path, "test_id,failed,duration_s\nFooTest,false,1.5\nBarTest,true,0.3\n")
    records = parse_csv(p)
    assert len(records) == 2
    foo = next(r for r in records if r["test_id"] == "FooTest")
    bar = next(r for r in records if r["test_id"] == "BarTest")
    assert foo["failed"] is False
    assert foo["duration_s"] == pytest.approx(1.5)
    assert bar["failed"] is True


def test_csv_custom_columns(tmp_path: Path) -> None:
    p = _make_csv(tmp_path, "name,result,time\nMyTest,passed,2.0\nOtherTest,failed,1.0\n")
    records = parse_csv(p, test_id_col="name", failed_col="result", duration_col="time")
    assert len(records) == 2
    my = next(r for r in records if r["test_id"] == "MyTest")
    assert my["failed"] is False


def test_csv_missing_required_column(tmp_path: Path) -> None:
    p = _make_csv(tmp_path, "name,time\nFoo,1.0\n")
    with pytest.raises(ValueError, match="missing required"):
        parse_csv(p)


def test_csv_string_booleans(tmp_path: Path) -> None:
    p = _make_csv(tmp_path, "test_id,failed\nT1,True\nT2,False\nT3,1\nT4,0\n")
    records = parse_csv(p)
    results = {r["test_id"]: r["failed"] for r in records}
    assert results["T1"] is True
    assert results["T2"] is False
    assert results["T3"] is True
    assert results["T4"] is False


def test_csv_no_duration_column_uses_floor(tmp_path: Path) -> None:
    from tcp.core.schema import MIN_DURATION_S

    p = _make_csv(tmp_path, "test_id,failed\nT1,false\n")
    records = parse_csv(p, duration_col="nonexistent")
    assert records[0]["duration_s"] == pytest.approx(MIN_DURATION_S)


# ===========================================================================
# End-to-end: OSS workflow (observe × N → rank)
# ===========================================================================


def test_e2e_oss_workflow(tmp_path: Path) -> None:
    """Full workflow: observe builds → rank → failing test rises."""
    hist = tmp_path / ".tcp"
    state = OSSState.init(hist, project="e2e")

    # 20 builds: "test_flaky" fails 15/20, others always pass
    for i in range(20):
        records = [
            {
                "test_id": "test_stable_a",
                "failed": False,
                "skipped": False,
                "duration_s": 1.0,
                "methods_run": 1,
            },
            {
                "test_id": "test_stable_b",
                "failed": False,
                "skipped": False,
                "duration_s": 2.0,
                "methods_run": 1,
            },
            {
                "test_id": "test_flaky",
                "failed": i < 15,
                "skipped": False,
                "duration_s": 0.5,
                "methods_run": 1,
            },
            {
                "test_id": "test_stable_c",
                "failed": False,
                "skipped": False,
                "duration_s": 1.5,
                "methods_run": 1,
            },
        ]
        state.observe(records)

    state.save()
    loaded = OSSState.load(hist)
    ranked = loaded.rank(["test_stable_a", "test_stable_b", "test_flaky", "test_stable_c"])

    assert ranked[0] == "test_flaky", f"Expected test_flaky first, got {ranked}"


# ===========================================================================
# OSS mode uses the evaluated failure-model settings
# ===========================================================================


def test_oss_failure_model_uses_thesis_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml

    import tcp.integrations.oss_state as oss_state
    from tcp.core.models.failure_model import FailureModel

    e2 = Path(__file__).resolve().parents[1] / "configs" / "experiments" / "e2.yaml"
    thesis = yaml.safe_load(e2.read_text())["failure_model"]
    built: list[FailureModel] = []

    class RecordingFailureModel(FailureModel):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(oss_state, "FailureModel", RecordingFailureModel)
    state = OSSState.init(tmp_path / "hist")
    state.observe(_make_records())
    state.rank([r["test_id"] for r in _make_records()])

    assert len(built) == 1
    assert {"retrain_every": built[0].retrain_every, "min_failures": built[0].min_failures} == thesis
