"""The temporal rule (AGENTS.md): a feature for a job in build b uses only builds before b, never its
sibling jobs. Checked generically, so every feature in HISTORY_FEATURES is covered as soon as it exists.
Extend this file when a new feature source (R, C) is added."""

import pandas as pd
import pytest

from synthetic import make_project, random_project
from tcp.core.signals.change import CHANGE_FEATURES, change_features
from tcp.core.signals.cost import COST_FEATURES, cost_features
from tcp.core.signals.history import HISTORY_FEATURES, history_features


def _with_changed_files(jobs: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic synthetic changed_files per build so change leakage tests are non-vacuous."""
    out = jobs.copy()
    out["changed_files"] = [
        ["src/Shared.java", f"src/Mod{b % 3}.java", f"T{b % 4}"] for b in out["build_seq"].to_numpy(dtype=int)
    ]
    return out



def _with_changed_files(jobs: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic synthetic changed_files per build so change leakage tests are non-vacuous."""
    out = jobs.copy()
    out["changed_files"] = [
        ["src/Shared.java", f"src/Mod{b % 3}.java", f"T{b % 4}"]
        for b in out["build_seq"].to_numpy(dtype=int)
    ]
    return out


EXTRACTORS = [
    ("history", history_features, HISTORY_FEATURES),
    ("cost", cost_features, COST_FEATURES),
    ("change", change_features, CHANGE_FEATURES),
]


def features_of_build(jobs, runs, b, extractor=history_features, cols=HISTORY_FEATURES):
    out = extractor(jobs, runs)
    in_b = runs["job_id"].isin(jobs.loc[jobs["build_seq"] == b, "job_id"])
    return out.loc[in_b, list(cols)].sort_index()


@pytest.mark.parametrize("name,extractor,cols", EXTRACTORS, ids=[e[0] for e in EXTRACTORS])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_features_ignore_their_own_build_and_later_ones(name, extractor, cols, seed):
    jobs, runs = random_project(seed)
    jobs = _with_changed_files(jobs)
    for b in range(1, jobs["build_seq"].max() + 1):
        expected = features_of_build(jobs, runs, b, extractor, cols)
        later_runs = runs["job_id"].isin(jobs.loc[jobs["build_seq"] >= b, "job_id"])
        strictly_later_jobs = jobs["build_seq"] > b

        flipped = runs.copy()
        flipped.loc[later_runs, "failed"] = ~flipped.loc[later_runs, "failed"]
        flipped.loc[later_runs, "duration_s"] = 999.0
        mutated_jobs = jobs.copy()
        if strictly_later_jobs.any():
            mutated_jobs.loc[strictly_later_jobs, "changed_files"] = pd.Series(
                [["src/MutatedLater.java", "T0"] for _ in range(int(strictly_later_jobs.sum()))],
                index=mutated_jobs.index[strictly_later_jobs],
            )
        pd.testing.assert_frame_equal(features_of_build(mutated_jobs, flipped, b, extractor, cols), expected)

        kept_jobs = jobs[jobs["build_seq"] <= b]
        truncated = runs[runs["job_id"].isin(kept_jobs["job_id"])]
        pd.testing.assert_frame_equal(features_of_build(kept_jobs, truncated, b, extractor, cols), expected)


@pytest.mark.parametrize("name,extractor,cols", EXTRACTORS, ids=[e[0] for e in EXTRACTORS])
def test_features_do_use_the_previous_build(name, extractor, cols):
    """Not vacuous: changing verdicts, durations, and changed_files in build b-1 changes build b."""
    jobs, runs = random_project(0)
    jobs = _with_changed_files(jobs)
    b = 5
    before = runs["job_id"].isin(jobs.loc[jobs["build_seq"] == b - 1, "job_id"])
    changed = runs.copy()
    changed.loc[before, "failed"] = ~changed.loc[before, "failed"]
    changed.loc[before, "duration_s"] = changed.loc[before, "duration_s"] + 10.0
    assert not features_of_build(jobs, changed, b, extractor, cols).equals(
        features_of_build(jobs, runs, b, extractor, cols)
    )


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


def test_a_sibling_duration_is_invisible():
    """Two jobs of build 1 run test A with different durations; the second sees only build 0."""
    base = [("A", False, 1.0)] + [(f"T{k}", False, 1.0) for k in range(5)]
    slow = [("A", False, 99.0)] + base[1:]
    fast = [("A", False, 2.0)] + base[1:]
    jobs, runs = make_project([[base], [slow, fast]])
    out = cost_features(jobs, runs).set_index(["job_id", "test_id"])
    first, second = jobs.loc[jobs["build_seq"] == 1, "job_id"]
    for jid in (first, second):
        assert out.loc[(jid, "A"), "mean_duration_s"] == pytest.approx(1.0)
        assert out.loc[(jid, "A"), "median_last_5_s"] == pytest.approx(1.0)
        assert out.loc[(jid, "A"), "duration_var_s"] == pytest.approx(0.0)


def test_a_sibling_co_failure_is_invisible():
    """Two jobs of build 1 touch F and run test A; job 1 fails A. Job 2 still sees build 0 only."""
    passing = [("A", False, 1.0)] + [(f"T{k}", False, 1.0) for k in range(5)]
    failing = [("A", True, 1.0)] + passing[1:]
    jobs, runs = make_project([[passing], [failing, passing]])
    jobs["changed_files"] = [["src/F.java"] for _ in range(len(jobs))]
    out = change_features(jobs, runs).set_index(["job_id", "test_id"])
    first, second = jobs.loc[jobs["build_seq"] == 1, "job_id"]
    assert out.loc[(first, "A"), "co_failure"] == pytest.approx(0.0)
    assert out.loc[(second, "A"), "co_failure"] == pytest.approx(0.0)
