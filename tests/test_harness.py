import numpy as np
import pytest

from synthetic import FAIL, PASS, job, make_project
from tcp.core.eval.baselines import OriginalOrder
from tcp.core.eval.harness import (
    PRE_RUN_JOB_COLUMNS,
    PRE_RUN_TEST_COLUMNS,
    assign_splits,
    eligible,
    replay,
    replay_optimal,
    summarize,
)
from tcp.core.eval.metrics import order_metrics
from tcp.core.schema import validate_pair


def ten_builds(fail_in=range(10)):
    return [[job(PASS, PASS, PASS, b in fail_in, PASS, PASS)] for b in range(10)]


# --- splits ----------------------------------------------------------------------------------------


def test_splits_count_whole_builds_in_time_order():
    builds = ten_builds()
    builds[6] = [job(PASS, FAIL, PASS, PASS, PASS, PASS), job(PASS, PASS, PASS, PASS, PASS, PASS)]
    jobs, runs = make_project(builds)
    validate_pair(jobs, runs)
    split = assign_splits(jobs, split_by="builds")
    per_build = split.groupby(jobs["build_seq"]).agg(set)
    assert all(len(s) == 1 for s in per_build)  # sibling jobs share a split
    assert [s.pop() for s in per_build] == ["train"] * 6 + ["validation"] + ["test"] * 3


def test_splits_by_eligible_jobs_follow_where_the_failures_are():
    jobs, _ = make_project(ten_builds(fail_in={0, 1, 2, 3, 4, 5, 8, 9}) + [[job(*[PASS] * 6)]] * 10)
    # 8 failing jobs in builds 0-5, 8, 9; 10 green builds after them
    split = assign_splits(jobs).groupby(jobs["build_seq"]).first()  # default: count eligible jobs
    assert split.iloc[:5].eq("train").all()  # 60% of 8 eligible -> 5 jobs (round(4.8))
    assert split.iloc[5] == "validation"  # 70% -> 6
    assert split.iloc[6:].eq("test").all()  # the last 2 failing jobs and the green tail
    by_builds = assign_splits(jobs, split_by="builds").groupby(jobs["build_seq"]).first()
    assert by_builds.iloc[12:14].eq("validation").all()  # counting builds puts the cuts at 12 and 14


def test_split_arguments_are_checked():
    jobs, _ = make_project(ten_builds())
    with pytest.raises(ValueError):
        assign_splits(jobs, (0.5, 0.5))
    with pytest.raises(ValueError):
        assign_splits(jobs, (0.6, 0.1, 0.2))
    with pytest.raises(ValueError):
        assign_splits(jobs, split_by="jobs")


def test_eligible_needs_a_failure_and_enough_tests():
    jobs, _ = make_project([[job(PASS, FAIL), job(*[PASS] * 6), job(FAIL, *[PASS] * 5)]])
    assert eligible(jobs).tolist() == [False, False, True]
    assert eligible(jobs, min_tests=2).tolist() == [True, False, True]


# --- replay ----------------------------------------------------------------------------------------


class Spy:
    """Records what a ranker can see: the columns it is given and the builds it has observed."""

    name = "spy"

    def __init__(self):
        self.observed: list[int] = []
        self.calls: list[dict] = []

    def order(self, job, tests):
        self.calls.append(
            {
                "job_id": job["job_id"],
                "build_seq": job["build_seq"],
                "job_keys": set(job),
                "test_columns": list(tests.columns),
                "observed": list(self.observed),
            }
        )
        return np.arange(len(tests))

    def observe(self, jobs, runs):
        assert jobs["build_seq"].nunique() == 1
        assert set(runs["job_id"]) == set(jobs["job_id"])
        self.observed.append(int(jobs["build_seq"].iloc[0]))


def test_a_ranker_never_sees_the_outcome_of_its_own_build():
    builds = ten_builds()
    builds[8] = [job(FAIL, *[PASS] * 5), job(PASS, FAIL, *[PASS] * 4)]  # two sibling jobs, both failing
    jobs, runs = make_project(builds)
    spy = Spy()
    replay(spy, jobs, runs, split="all")
    assert len(spy.calls) == 11
    for call in spy.calls:
        assert call["observed"] == list(range(call["build_seq"]))  # every earlier build, nothing later
        assert call["test_columns"] == list(PRE_RUN_TEST_COLUMNS)
        assert call["job_keys"] <= set(PRE_RUN_JOB_COLUMNS)
        assert not call["job_keys"] & {"has_failure", "is_offender"}
    siblings = [c for c in spy.calls if c["build_seq"] == 8]
    assert [c["observed"][-1] for c in siblings] == [7, 7]  # the second sibling did not see the first


def test_replay_scores_the_order_the_ranker_returns():
    jobs, runs = make_project([[job(PASS, PASS, FAIL, PASS, PASS, FAIL, durations=[1, 2, 3, 4, 5, 6])]])
    out = replay(OriginalOrder(), jobs, runs, split="all")
    expected = order_metrics([PASS, PASS, FAIL, PASS, PASS, FAIL], [1, 2, 3, 4, 5, 6])
    row = out.iloc[0]
    assert row["ranker"] == "original"
    assert (row["n_tests"], row["n_failed"], row["split"]) == (6, 2, "train")
    for key, value in expected.items():
        assert row[key] == pytest.approx(value)


def test_replay_scores_only_eligible_jobs_of_the_split():
    jobs, runs = make_project(ten_builds(fail_in={1, 6, 7, 9}))
    out = replay(OriginalOrder(), jobs, runs, split_by="builds")
    assert out["build_seq"].tolist() == [7, 9]
    assert out["split"].eq("test").all()
    validation = replay(OriginalOrder(), jobs, runs, split="validation", split_by="builds")
    assert validation["build_seq"].tolist() == [6]
    # counted in eligible jobs (4): train ends with the 2nd (build 6), validation holds the 3rd (build 7)
    assert replay(OriginalOrder(), jobs, runs)["build_seq"].tolist() == [9]
    assert replay(OriginalOrder(), jobs, runs, split="all")["build_seq"].tolist() == [1, 6, 7, 9]


def test_replay_rejects_an_order_that_is_not_a_permutation():
    class Broken(OriginalOrder):
        name = "broken"

        def order(self, job, tests):
            return np.zeros(len(tests), dtype=int)

    jobs, runs = make_project(ten_builds())
    with pytest.raises(ValueError, match="broken"):
        replay(Broken(), jobs, runs)


def test_optimal_is_the_ceiling():
    durations = [5, 1, 3, 2, 8, 1]
    jobs, runs = make_project([[job(FAIL, PASS, PASS, FAIL, FAIL, PASS, durations=durations)]])
    best = replay_optimal(jobs, runs, split="all").iloc[0]
    original = replay(OriginalOrder(), jobs, runs, split="all").iloc[0]
    assert best["apfd"] > original["apfd"]
    assert best["apfdc"] > original["apfdc"]
    assert best["ttff_s"] == 2.0  # the shortest failing test runs first


def test_summarize_reports_all_failing_jobs_and_the_offenders():
    build_8_job = 1000 + 11 * 8  # one job per build, ids 11 apart
    jobs, runs = make_project(ten_builds(fail_in={7, 8, 9}), offenders={build_8_job})
    out = replay(OriginalOrder(), jobs, runs, split="all")
    table = summarize(out).set_index("subset")
    assert table.loc["failing", "jobs"] == 3
    assert table.loc["offenders", "jobs"] == 1
    assert table.loc["failing", "apfd"] == pytest.approx(out["apfd"].mean())
