import numpy as np
import pandas as pd
import pytest

from synthetic import FAIL, PASS, job, make_project
from tcp.core.eval.baselines import FixedOrder, OriginalOrder, RandomOrder, RecentlyFailed, ShortestFirst
from tcp.core.eval.harness import replay

JOB = {"job_id": 1}


def suite(*names):
    return pd.DataFrame({"test_id": list(names), "orig_index": range(len(names))})


def build_runs(rows):
    """rows: (job_id, test_id, failed, duration) in original order within each job."""
    df = pd.DataFrame(rows, columns=["job_id", "test_id", "failed", "duration_s"])
    df["orig_index"] = df.groupby("job_id").cumcount()
    return df


def names(tests, order):
    return tests["test_id"].iloc[np.asarray(order)].tolist()


def test_original_order_keeps_the_ci_order():
    t = suite("A", "B", "C")
    assert names(t, OriginalOrder().order(JOB, t)) == ["A", "B", "C"]


def test_random_order_is_seeded():
    t = suite(*"ABCDEFGHIJ")
    first = RandomOrder(3).order(JOB, t)
    assert sorted(first) == list(range(10))
    assert np.array_equal(first, RandomOrder(3).order(JOB, t))
    assert not np.array_equal(first, RandomOrder(4).order(JOB, t))


def test_shortest_first_uses_mean_past_durations():
    r = ShortestFirst()
    r.observe(None, build_runs([(1, "A", False, 9.0), (1, "B", False, 1.0), (1, "C", False, 4.0)]))
    r.observe(None, build_runs([(2, "A", False, 1.0), (2, "C", False, 4.0)]))
    assert r.estimate(["A", "B", "C"]).tolist() == [5.0, 1.0, 4.0]
    t = suite("A", "B", "C", "NEW")
    # NEW has no history: it gets the median of the known estimates (4.0) and ties after C
    assert names(t, r.order(JOB, t)) == ["B", "C", "NEW", "A"]


def test_shortest_first_without_history_keeps_the_original_order():
    t = suite("A", "B", "C")
    assert names(t, ShortestFirst().order(JOB, t)) == ["A", "B", "C"]


def test_recently_failed_smooths_failures():
    r = RecentlyFailed(alpha=0.8)
    r.observe(None, build_runs([(1, "A", True, 1.0), (1, "B", False, 1.0)]))
    assert r.scores(["A", "B"]) == pytest.approx([0.8, 0.0])
    r.observe(None, build_runs([(2, "A", False, 1.0), (2, "B", True, 1.0)]))
    assert r.scores(["A", "B"]) == pytest.approx([0.16, 0.8])
    t = suite("C", "A", "B")
    assert names(t, r.order(JOB, t)) == ["B", "A", "C"]


def test_recently_failed_updates_sibling_jobs_in_job_order():
    r = RecentlyFailed(alpha=0.8)
    r.observe(None, build_runs([(8, "A", False, 1.0), (7, "A", True, 1.0)]))  # job 7 ran first
    assert r.scores(["A"]) == pytest.approx([0.16])


def test_recently_failed_checks_alpha():
    with pytest.raises(ValueError):
        RecentlyFailed(alpha=0)


def test_fixed_order_replays_a_given_order():
    r = FixedOrder("published", {1: ["C", "A", "C", "B"]})
    t = suite("A", "B", "C", "D", "E")
    # C keeps its first position; D and E are not listed and run last, in their original order
    assert names(t, r.order(JOB, t)) == ["C", "A", "B", "D", "E"]
    with pytest.raises(KeyError, match="published"):
        r.order({"job_id": 2}, t)


def test_recently_failed_through_the_harness():
    """In build 1, the test that failed in build 0 runs first; build 0 itself runs in CI order."""
    jobs, runs = make_project(
        [[job(PASS, PASS, PASS, PASS, PASS, FAIL)], [job(PASS, PASS, PASS, PASS, PASS, FAIL)]]
    )
    out = replay(RecentlyFailed(), jobs, runs, split="all").set_index("build_seq")
    assert out.loc[0, "apfd"] == pytest.approx(1 - 6 / 6 + 1 / 12)
    assert out.loc[1, "apfd"] == pytest.approx(1 - 1 / 6 + 1 / 12)
