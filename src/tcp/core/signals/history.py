"""History features for P, the failure model (Phase 2).

One row per (job, test): what the test's own past says about whether it fails now. The rule (AGENTS.md):
a feature for a job in build b uses only runs from builds with `build_seq < b`, never its sibling jobs.
`TestHistory` keeps the running state and is the single implementation, used both to build training
tables (`history_features`) and to rank live, so the two cannot drift apart.
`tests/test_no_leakage.py` checks the rule; extend it with every new feature.

Features (NaN means "never happened", which XGBoost handles natively):

  runs               earlier runs of the test (sibling jobs of one build count separately)
  fails              earlier failing runs
  fail_rate          fails / runs (NaN without history)
  is_new             no earlier run at all
  last_failed        the most recent run failed
  fail_streak        failing runs in a row up to the most recent run
  runs_since_fail    runs since the most recent failure
  builds_since_fail  builds since the build of the most recent failure
  builds_since_run   builds since the test last ran
  age_builds         builds since the test first ran
  fails_last_5       failures among the last 5 runs (fewer if it ran less often)
  fails_last_10      failures among the last 10 runs
  flips              verdict changes between consecutive runs (a flakiness hint)
  ewma_fast          exponentially smoothed failure, alpha 0.8 (the recently-failed score)
  ewma_slow          the same with alpha 0.2: a longer memory
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HISTORY_FEATURES: tuple[str, ...] = (
    "runs",
    "fails",
    "fail_rate",
    "is_new",
    "last_failed",
    "fail_streak",
    "runs_since_fail",
    "builds_since_fail",
    "builds_since_run",
    "age_builds",
    "fails_last_5",
    "fails_last_10",
    "flips",
    "ewma_fast",
    "ewma_slow",
)
ALPHA_FAST = 0.8
ALPHA_SLOW = 0.2
LONG_WINDOW = 10
SHORT_WINDOW = 5


@dataclass(slots=True)
class _Record:
    first_build: int
    runs: int = 0
    fails: int = 0
    last_failed: bool = False
    streak: int = 0
    runs_since_fail: float = np.nan
    last_fail_build: float = np.nan
    last_build: int = 0
    flips: int = 0
    ewma_fast: float = 0.0
    ewma_slow: float = 0.0
    recent: deque = field(default_factory=lambda: deque(maxlen=LONG_WINDOW))


_NEW_TEST_VALUES = dict.fromkeys(HISTORY_FEATURES, np.nan) | {
    "runs": 0.0,
    "fails": 0.0,
    "is_new": 1.0,
    "last_failed": 0.0,
    "fail_streak": 0.0,
    "fails_last_5": 0.0,
    "fails_last_10": 0.0,
    "flips": 0.0,
    "ewma_fast": 0.0,
    "ewma_slow": 0.0,
}
_NEW_TEST = np.array([_NEW_TEST_VALUES[f] for f in HISTORY_FEATURES])


class TestHistory:
    """Per-test running state. Call `features` for the jobs of a build, then `observe` that build."""

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self) -> None:
        self._tests: dict[str, _Record] = {}
        self._last_observed = -1

    def features(self, test_ids: Sequence[str], build_seq: int) -> np.ndarray:
        """Feature matrix (len(test_ids) x len(HISTORY_FEATURES)) for tests about to run in `build_seq`."""
        if build_seq <= self._last_observed:
            raise ValueError(f"build {build_seq} already observed: its features would see its own results")
        out = np.empty((len(test_ids), len(HISTORY_FEATURES)))
        for i, t in enumerate(test_ids):
            r = self._tests.get(t)
            out[i] = _NEW_TEST if r is None else self._row(r, build_seq)
        return out

    @staticmethod
    def _row(r: _Record, build_seq: int) -> list[float]:
        recent = list(r.recent)
        return [
            r.runs,
            r.fails,
            r.fails / r.runs,
            0.0,
            float(r.last_failed),
            r.streak,
            r.runs_since_fail,
            build_seq - r.last_fail_build,
            build_seq - r.last_build,
            build_seq - r.first_build,
            sum(recent[-SHORT_WINDOW:]),
            sum(recent),
            r.flips,
            r.ewma_fast,
            r.ewma_slow,
        ]

    def observe(self, runs: pd.DataFrame, build_seq: int) -> None:
        """Results of one finished build (columns job_id, test_id, orig_index, failed), in build order.
        Runs are applied job by job (by job id), each job's tests in their original order."""
        if build_seq <= self._last_observed:
            raise ValueError(f"builds must be observed in order: {build_seq} after {self._last_observed}")
        self._last_observed = build_seq
        run_order = np.lexsort((runs["orig_index"].to_numpy(), runs["job_id"].to_numpy()))
        tests = runs["test_id"].to_numpy()[run_order]
        failed = runs["failed"].to_numpy(dtype=bool)[run_order]
        for t, f in zip(tests, failed, strict=True):
            r = self._tests.get(t)
            if r is None:
                r = self._tests[t] = _Record(first_build=build_seq)
            elif f != r.last_failed:
                r.flips += 1
            r.runs += 1
            r.last_build = build_seq
            r.recent.append(int(f))
            r.ewma_fast = ALPHA_FAST * f + (1 - ALPHA_FAST) * r.ewma_fast
            r.ewma_slow = ALPHA_SLOW * f + (1 - ALPHA_SLOW) * r.ewma_slow
            if f:
                r.fails += 1
                r.streak += 1
                r.runs_since_fail = 0.0
                r.last_fail_build = build_seq
            else:
                r.streak = 0
                r.runs_since_fail += 1  # stays NaN until the first failure
            r.last_failed = bool(f)


def history_features(jobs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """HISTORY_FEATURES for every run in `runs` (same index), each computed only from the builds before
    its job's build. Columns: job_id, test_id, *HISTORY_FEATURES."""
    build_of = dict(zip(jobs["job_id"], jobs["build_seq"], strict=True))
    build = runs["job_id"].map(build_of)
    if build.isna().any():
        raise ValueError("runs contain jobs that are not in `jobs`")
    history = TestHistory()
    blocks = []
    for build_seq, build_runs in runs.groupby(build.astype("int64"), sort=True):
        values = history.features(build_runs["test_id"].tolist(), int(build_seq))
        blocks.append(pd.DataFrame(values, index=build_runs.index, columns=list(HISTORY_FEATURES)))
        history.observe(build_runs, int(build_seq))
    out = pd.concat(blocks).reindex(runs.index) if blocks else pd.DataFrame(columns=list(HISTORY_FEATURES))
    out.insert(0, "test_id", runs["test_id"])
    out.insert(0, "job_id", runs["job_id"])
    return out
