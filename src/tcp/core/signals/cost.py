"""Cost features and estimates for C (Phase 3): historical test execution cost.

One row per (job, test): what the test's own past durations say about how long it takes to run.
The temporal rule (AGENTS.md): a feature or estimate for a job in build `b` uses only runs from
builds with `build_seq < b`, never its sibling jobs. `TestCost` keeps the running state and is the
single implementation, used both to build feature tables (`cost_features`) and to score live, so the
two cannot drift apart. `tests/test_no_leakage.py` checks the rule.

Features (`NaN` means "never observed with a valid duration"):

  mean_duration_s  all-time mean duration (Welford online update)
  median_last_5_s  median duration over the last 5 observed runs
  duration_var_s   sample variance of duration (0.0 after 1 run, ddof=1 for >= 2 runs)
"""

from __future__ import annotations

import math
import statistics
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tcp.core.schema import MIN_DURATION_S

COST_FEATURES: tuple[str, ...] = (
    "mean_duration_s",
    "median_last_5_s",
    "duration_var_s",
)
COST_WINDOW = 5
DEFAULT_COLD_START_S = 1.0

_NO_HISTORY = np.array([np.nan, np.nan, np.nan], dtype=float)


@dataclass(slots=True)
class _CostRecord:
    runs: int = 0
    mean: float = 0.0
    m2: float = 0.0
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=COST_WINDOW))


class TestCost:
    """Per-test running duration state. Call `features`/`estimate` for a build, then `observe` it."""

    __test__ = False  # not a pytest test class, despite the name
    name = "cost"

    def __init__(self) -> None:
        self._tests: dict[str, _CostRecord] = {}
        self._last_observed = -1

    def features(self, test_ids: Sequence[str], build_seq: int) -> np.ndarray:
        """Feature matrix (len(test_ids) x len(COST_FEATURES)) for tests about to run in `build_seq`."""
        if build_seq <= self._last_observed:
            raise ValueError(f"build {build_seq} already observed: its features would see its own results")
        out = np.empty((len(test_ids), len(COST_FEATURES)), dtype=float)
        for i, t in enumerate(test_ids):
            r = self._tests.get(t)
            out[i] = _NO_HISTORY if r is None else self._row(r)
        return out

    @staticmethod
    def _row(r: _CostRecord) -> list[float]:
        var = max(0.0, r.m2 / (r.runs - 1)) if r.runs >= 2 else 0.0
        return [
            r.mean,
            float(statistics.median(r.recent)),
            var,
        ]

    def estimate(
        self,
        test_ids: Sequence[str],
        build_seq: int,
        *,
        stat: str = "median_last_5",
    ) -> np.ndarray:
        """Positive cost estimate C(t) >= MIN_DURATION_S for each test in `test_ids`.

        Tests without prior valid runs receive the median estimate among known tests in this job,
        or `DEFAULT_COLD_START_S` (1.0 s) when no test in the job has history yet.
        """
        if stat == "median_last_5":
            col = 1
        elif stat == "mean":
            col = 0
        else:
            raise ValueError(f"stat must be 'median_last_5' or 'mean', got {stat!r}")
        raw = self.features(test_ids, build_seq)[:, col]
        if raw.size == 0:
            return raw
        known = ~np.isnan(raw)
        fallback = float(np.median(raw[known])) if known.any() else DEFAULT_COLD_START_S
        return np.maximum(np.where(known, raw, fallback), MIN_DURATION_S)

    def observe(self, runs: pd.DataFrame, build_seq: int) -> None:
        """Results of one finished build (columns job_id, test_id, orig_index, duration_s), in build order.

        Missing/non-finite (`NaN`, `inf`) durations are ignored so they cannot poison running statistics;
        finite non-positive durations (`<= 0`) are clamped to `MIN_DURATION_S`.
        """
        if build_seq <= self._last_observed:
            raise ValueError(f"builds must be observed in order: {build_seq} after {self._last_observed}")
        self._last_observed = build_seq
        if len(runs) == 0:
            return
        run_order = np.lexsort((runs["orig_index"].to_numpy(), runs["job_id"].to_numpy()))
        tests = runs["test_id"].to_numpy()[run_order]
        durations = runs["duration_s"].to_numpy(dtype=float)[run_order]
        for t, raw_d in zip(tests, durations, strict=True):
            d = float(raw_d)
            if not math.isfinite(d):
                continue
            if d < MIN_DURATION_S:
                d = MIN_DURATION_S
            r = self._tests.get(t)
            if r is None:
                r = self._tests[t] = _CostRecord()
            r.runs += 1
            delta = d - r.mean
            r.mean += delta / r.runs
            delta2 = d - r.mean
            r.m2 += delta * delta2
            r.recent.append(d)


def cost_features(jobs: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """COST_FEATURES for every run in `runs` (same index), each computed only from builds before
    its job's build. Columns: job_id, test_id, *COST_FEATURES."""
    build_of = dict(zip(jobs["job_id"], jobs["build_seq"], strict=True))
    build = runs["job_id"].map(build_of)
    if build.isna().any():
        raise ValueError("runs contain jobs that are not in `jobs`")
    cost = TestCost()
    blocks = []
    for build_seq, build_runs in runs.groupby(build.astype("int64"), sort=True):
        values = cost.features(build_runs["test_id"].tolist(), int(build_seq))
        blocks.append(pd.DataFrame(values, index=build_runs.index, columns=list(COST_FEATURES)))
        cost.observe(build_runs, int(build_seq))
    out = pd.concat(blocks).reindex(runs.index) if blocks else pd.DataFrame(columns=list(COST_FEATURES))
    out.insert(0, "test_id", runs["test_id"])
    out.insert(0, "job_id", runs["job_id"])
    return out
