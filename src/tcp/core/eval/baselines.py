"""Baseline rankers for E1 (Phase 2). Each follows the `Ranker` protocol of tcp.core.eval.harness.

  OriginalOrder    the order the CI ran the tests in (`orig_index`)
  RandomOrder      a seeded random permutation; E1 averages 10 seeds
  ShortestFirst    historical mean duration, shortest first
  RecentlyFailed   exponentially smoothed failure history, score <- alpha * failed + (1 - alpha) * score
  FixedOrder       a given order per job, such as the orders RTPTorrent publishes in `baseline/`

Ties keep the original order, so a ranker without history behaves like OriginalOrder.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def _by_score_desc(score: np.ndarray) -> np.ndarray:
    """Positions sorted by descending score, ties in the given (original) order."""
    return np.lexsort((np.arange(score.size), -score))


class OriginalOrder:
    name = "original"

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        return np.argsort(tests["orig_index"].to_numpy(), kind="stable")

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        pass


class RandomOrder:
    name = "random"

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._rng = np.random.default_rng(seed)

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        return self._rng.permutation(len(tests))

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        pass


class ShortestFirst:
    """Mean of each test's past durations, shortest first. A test without history gets the median
    estimate of the job's tests that have one, so new tests land mid-pack rather than first or last."""

    name = "shortest_first"

    def __init__(self) -> None:
        self._total: dict[str, float] = {}
        self._count: dict[str, int] = {}

    def estimate(self, test_ids: Sequence[str]) -> np.ndarray:
        est = np.array([self._total.get(t, np.nan) / self._count.get(t, 1) for t in test_ids], dtype=float)
        known = ~np.isnan(est)
        return np.where(known, est, np.median(est[known]) if known.any() else 0.0)

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        return _by_score_desc(-self.estimate(tests["test_id"].tolist()))

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        for t, d in zip(runs["test_id"], runs["duration_s"], strict=True):
            self._total[t] = self._total.get(t, 0.0) + d
            self._count[t] = self._count.get(t, 0) + 1


class RecentlyFailed:
    """History-based prioritization by exponential smoothing (Kim and Porter, ICSE 2002), the
    "recently failed" baseline RTPTorrent publishes with alpha = 0.8: a test that failed in the last
    observed job scores at least 0.8; one that passed keeps a fifth of its score."""

    name = "recently_failed"

    def __init__(self, alpha: float = 0.8) -> None:
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = alpha
        self._score: dict[str, float] = {}

    def scores(self, test_ids: Sequence[str]) -> np.ndarray:
        return np.array([self._score.get(t, 0.0) for t in test_ids], dtype=float)

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        return _by_score_desc(self.scores(tests["test_id"].tolist()))

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        a = self.alpha
        run_order = np.lexsort((runs["orig_index"].to_numpy(), runs["job_id"].to_numpy()))
        for t, f in zip(
            runs["test_id"].to_numpy()[run_order], runs["failed"].to_numpy()[run_order], strict=True
        ):
            self._score[t] = a * float(f) + (1 - a) * self._score.get(t, 0.0)


class FixedOrder:
    """Replays a given order per job: {job_id: [test_id, ...]} in execution order. A test listed twice
    keeps its first position; a test the order leaves out runs after the listed ones, in its original
    order. A job without a given order is an error, so a gap in the published files cannot pass unseen."""

    def __init__(self, name: str, orders: Mapping[int, Sequence[str]]) -> None:
        self.name = name
        self._orders = orders

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        job_id = int(job["job_id"])
        if job_id not in self._orders:
            raise KeyError(f"{self.name}: no order given for job {job_id}")
        position: dict[str, int] = {}
        for k, t in enumerate(self._orders[job_id]):
            position.setdefault(t, k)
        given = np.array([position.get(t, len(position)) for t in tests["test_id"]], dtype=float)
        return _by_score_desc(-given)

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        pass
