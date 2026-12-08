"""The temporal rule (AGENTS.md): a feature for a job in build b uses only builds before b, never its
sibling jobs. Checked generically, so every feature in HISTORY_FEATURES is covered as soon as it exists.
Extend this file when a new feature source (R, C) is added."""

import pandas as pd
import pytest

from synthetic import make_project, random_project
from tcp.core.signals.history import HISTORY_FEATURES, history_features


def features_of_build(jobs, runs, b):
    out = history_features(jobs, runs)
    in_b = runs["job_id"].isin(jobs.loc[jobs["build_seq"] == b, "job_id"])
    return out.loc[in_b, list(HISTORY_FEATURES)].sort_index()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_features_ignore_their_own_build_and_later_ones(seed):
    jobs, runs = random_project(seed)
    for b in range(1, jobs["build_seq"].max() + 1):
        expected = features_of_build(jobs, runs, b)
        later = runs["job_id"].isin(jobs.loc[jobs["build_seq"] >= b, "job_id"])

        flipped = runs.copy()
        flipped.loc[later, "failed"] = ~flipped.loc[later, "failed"]
        flipped.loc[later, "duration_s"] = 999.0
        pd.testing.assert_frame_equal(features_of_build(jobs, flipped, b), expected)

        kept_jobs = jobs[jobs["build_seq"] <= b]
        truncated = runs[runs["job_id"].isin(kept_jobs["job_id"])]
        pd.testing.assert_frame_equal(features_of_build(kept_jobs, truncated, b), expected)


def test_features_do_use_the_previous_build():
    """Not vacuous: flipping build b-1 changes the features of build b."""
    jobs, runs = random_project(0)
    b = 5
    before = runs["job_id"].isin(jobs.loc[jobs["build_seq"] == b - 1, "job_id"])
    flipped = runs.copy()
    flipped.loc[before, "failed"] = ~flipped.loc[before, "failed"]
    assert not features_of_build(jobs, flipped, b).equals(features_of_build(jobs, runs, b))


def test_a_sibling_failure_is_invisible():
    """Two jobs of build 1 run test A; the first fails it. The second still sees A as never failed."""
    passing = [("A", False, 1.0)] + [(f"T{k}", False, 1.0) for k in range(5)]
    failing = [("A", True, 1.0)] + passing[1:]
    jobs, runs = make_project([[passing], [failing, passing]])
    out = history_features(jobs, runs).set_index(["job_id", "test_id"])
    first, second = jobs.loc[jobs["build_seq"] == 1, "job_id"]
    assert out.loc[(second, "A"), "fails"] == 0
    assert out.loc[(first, "A"), "fails"] == 0
    assert out.loc[(second, "A"), "runs"] == 1  # only build 0
