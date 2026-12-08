"""History features for P, checked on a sequence worked by hand."""

import numpy as np
import pandas as pd
import pytest

from synthetic import random_project
from tcp.core.eval.baselines import RecentlyFailed
from tcp.core.signals.history import HISTORY_FEATURES, TestHistory, history_features


def runs_of(job_id, verdicts):
    """One job's runs: verdicts maps test id -> failed, in original order."""
    return pd.DataFrame(
        {
            "job_id": job_id,
            "test_id": list(verdicts),
            "orig_index": range(len(verdicts)),
            "failed": list(verdicts.values()),
        }
    )


def as_dict(matrix, row=0):
    return dict(zip(HISTORY_FEATURES, matrix[row], strict=True))


def test_a_new_test_has_no_history():
    f = as_dict(TestHistory().features(["A"], build_seq=0))
    assert f["is_new"] == 1 and f["runs"] == 0 and f["ewma_fast"] == 0
    assert np.isnan(f["fail_rate"]) and np.isnan(f["builds_since_run"]) and np.isnan(f["runs_since_fail"])


def test_features_after_fail_pass_pass_fail():
    """Test A fails in build 0, passes in 1 and 2 (skipped in 3), fails in 4; scored in build 6."""
    h = TestHistory()
    for build, failed in [(0, True), (1, False), (2, False), (4, True)]:
        h.observe(runs_of(100 + build, {"A": failed, "B": False}), build)
    f = as_dict(h.features(["A"], build_seq=6))
    assert f["runs"] == 4 and f["fails"] == 2 and f["fail_rate"] == 0.5 and f["is_new"] == 0
    assert f["last_failed"] == 1 and f["fail_streak"] == 1 and f["runs_since_fail"] == 0
    assert f["builds_since_fail"] == 2 and f["builds_since_run"] == 2 and f["age_builds"] == 6
    assert f["fails_last_5"] == 2 and f["fails_last_10"] == 2
    assert f["flips"] == 2  # fail -> pass, pass -> fail
    assert f["ewma_fast"] == pytest.approx(0.8 + 0.2 * (0.2 * 0.2 * 0.8))  # 0.8064
    assert f["ewma_slow"] == pytest.approx(0.2 + 0.8 * (0.8 * 0.8 * 0.2))  # 0.3024
    b = as_dict(h.features(["B"], build_seq=6))
    assert b["fails"] == 0 and b["flips"] == 0 and np.isnan(b["builds_since_fail"])


def test_streak_and_windows():
    h = TestHistory()
    for build in range(12):
        h.observe(runs_of(build, {"A": build >= 9}), build)  # 9 passes, then 3 failures
    f = as_dict(h.features(["A"], build_seq=12))
    assert f["fail_streak"] == 3 and f["fails_last_5"] == 3 and f["fails_last_10"] == 3
    assert f["runs_since_fail"] == 0 and f["flips"] == 1


def test_sibling_runs_count_separately_in_job_order():
    h = TestHistory()
    both = pd.concat([runs_of(8, {"A": False}), runs_of(7, {"A": True})])  # job 7 ran first
    h.observe(both, 0)
    f = as_dict(h.features(["A"], build_seq=1))
    assert f["runs"] == 2 and f["last_failed"] == 0 and f["runs_since_fail"] == 1


def test_builds_must_come_in_order():
    h = TestHistory()
    h.observe(runs_of(1, {"A": True}), 3)
    with pytest.raises(ValueError):
        h.features(["A"], build_seq=3)
    with pytest.raises(ValueError):
        h.observe(runs_of(2, {"A": True}), 2)


def test_history_features_keeps_the_runs_index_and_ids():
    jobs = pd.DataFrame({"job_id": [10, 20], "build_seq": [0, 1]})
    runs = pd.concat([runs_of(20, {"A": False}), runs_of(10, {"A": True, "B": False})])
    runs.index = ["x", "y", "z"]
    out = history_features(jobs, runs)
    assert out.index.tolist() == ["x", "y", "z"]
    assert out[["job_id", "test_id"]].values.tolist() == [[20, "A"], [10, "A"], [10, "B"]]
    assert out.loc["x", "fails"] == 1 and out.loc["y", "is_new"] == 1


def test_ewma_fast_is_the_recently_failed_score():
    """Two implementations, one number: the feature equals the RecentlyFailed baseline's score."""
    jobs, runs = random_project(seed=3)
    feats = history_features(jobs, runs)
    build = runs["job_id"].map(dict(zip(jobs["job_id"], jobs["build_seq"], strict=True)))
    rf = RecentlyFailed(alpha=0.8)
    for b in sorted(build.unique()):
        in_b = build == b
        assert rf.scores(runs.loc[in_b, "test_id"].tolist()) == pytest.approx(
            feats.loc[in_b, "ewma_fast"].to_numpy()
        )
        rf.observe(None, runs[in_b])
