"""Cost features and estimates for C, checked on hand-worked sequences and corrupt inputs."""

import numpy as np
import pandas as pd
import pytest

from tcp.core.schema import MIN_DURATION_S
from tcp.core.signals.cost import COST_FEATURES, DEFAULT_COLD_START_S, TestCost, cost_features


def runs_of(job_id, durations):
    """One job's runs: durations maps test_id -> duration_s, in original order."""
    return pd.DataFrame(
        {
            "job_id": job_id,
            "test_id": list(durations),
            "orig_index": range(len(durations)),
            "duration_s": list(durations.values()),
        }
    )


def as_dict(matrix, row=0):
    return dict(zip(COST_FEATURES, matrix[row], strict=True))


def test_unseen_test_has_nan_features_and_cold_start_estimate():
    c = TestCost()
    f = as_dict(c.features(["A"], build_seq=0))
    assert all(np.isnan(v) for v in f.values())
    assert c.estimate(["A", "B"], build_seq=0) == pytest.approx([DEFAULT_COLD_START_S, DEFAULT_COLD_START_S])
    assert c.estimate([], build_seq=0).size == 0


def test_single_observation_has_zero_variance():
    c = TestCost()
    c.observe(runs_of(1, {"A": 4.0}), build_seq=0)
    f = as_dict(c.features(["A"], build_seq=1))
    assert f["mean_duration_s"] == pytest.approx(4.0)
    assert f["median_last_5_s"] == pytest.approx(4.0)
    assert f["duration_var_s"] == pytest.approx(0.0)


def test_mean_median_last_5_and_welford_variance():
    c = TestCost()
    # 7 runs: first two are spikes (100, 50), last 5 are [1, 2, 3, 4, 10] -> median_last_5 = 3.0
    durations = [100.0, 50.0, 1.0, 2.0, 3.0, 4.0, 10.0]
    for b, d in enumerate(durations):
        c.observe(runs_of(10 + b, {"A": d}), build_seq=b)
    f = as_dict(c.features(["A"], build_seq=7))
    assert f["mean_duration_s"] == pytest.approx(np.mean(durations))
    assert f["median_last_5_s"] == pytest.approx(3.0)
    assert f["duration_var_s"] == pytest.approx(np.var(durations, ddof=1))


def test_cold_start_uses_job_median_of_known_tests():
    c = TestCost()
    c.observe(runs_of(1, {"A": 2.0, "B": 8.0, "C": 10.0}), build_seq=0)
    # Known median_last_5 values in build 1: [2.0, 8.0, 10.0] -> job median is 8.0
    est = c.estimate(["A", "NEW", "B", "C"], build_seq=1)
    assert est == pytest.approx([2.0, 8.0, 8.0, 10.0])
    est_mean = c.estimate(["A", "NEW", "B", "C"], build_seq=1, stat="mean")
    assert est_mean == pytest.approx([2.0, 8.0, 8.0, 10.0])


def test_corrupt_nan_and_non_positive_durations_do_not_poison_stats():
    c = TestCost()
    # Build 0: valid 2.0 s for A, only NaN for B
    c.observe(runs_of(1, {"A": 2.0, "B": np.nan}), build_seq=0)
    # Build 1: NaN and inf for A must be skipped; -5.0 and 0.0 for C must clamp to MIN_DURATION_S
    c.observe(runs_of(2, {"A": np.nan, "C": -5.0}), build_seq=1)
    c.observe(runs_of(3, {"A": np.inf, "C": 0.0}), build_seq=2)
    c.observe(runs_of(4, {"A": 4.0}), build_seq=3)

    fa = as_dict(c.features(["A"], build_seq=4))
    assert fa["mean_duration_s"] == pytest.approx(3.0)
    assert fa["median_last_5_s"] == pytest.approx(3.0)
    assert fa["duration_var_s"] == pytest.approx(2.0)

    # B only ever had NaN -> still unseen in features, cold-start fallback in estimate
    fb = as_dict(c.features(["B"], build_seq=4))
    assert all(np.isnan(v) for v in fb.values())

    fc = as_dict(c.features(["C"], build_seq=4))
    assert fc["mean_duration_s"] == pytest.approx(MIN_DURATION_S)
    assert fc["median_last_5_s"] == pytest.approx(MIN_DURATION_S)
    assert fc["duration_var_s"] == pytest.approx(0.0)

    est = c.estimate(["A", "B", "C"], build_seq=4)
    assert np.all(np.isfinite(est))
    assert np.all(est >= MIN_DURATION_S)
    assert est == pytest.approx([3.0, np.median([3.0, MIN_DURATION_S]), MIN_DURATION_S])


def test_builds_must_come_in_order():
    c = TestCost()
    c.observe(runs_of(1, {"A": 1.0}), build_seq=3)
    with pytest.raises(ValueError):
        c.features(["A"], build_seq=3)
    with pytest.raises(ValueError):
        c.estimate(["A"], build_seq=3)
    with pytest.raises(ValueError):
        c.observe(runs_of(2, {"A": 1.0}), build_seq=2)


def test_cost_features_keeps_runs_index_and_ids():
    jobs = pd.DataFrame({"job_id": [10, 20], "build_seq": [0, 1]})
    runs = pd.concat([runs_of(20, {"A": 5.0}), runs_of(10, {"A": 2.0, "B": 4.0})])
    runs.index = ["x", "y", "z"]
    out = cost_features(jobs, runs)
    assert out.index.tolist() == ["x", "y", "z"]
    assert out[["job_id", "test_id"]].values.tolist() == [[20, "A"], [10, "A"], [10, "B"]]
    assert out.loc["x", "mean_duration_s"] == pytest.approx(2.0)
    assert np.isnan(out.loc["y", "mean_duration_s"])
