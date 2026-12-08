"""P(fail), the failure model (Phase 2): XGBoost on the history features, retrained as history grows.

`FailureModel` is a ranker (tcp.core.eval.harness.Ranker). For every finished build it records each run's
history features as they were before the build, with the run's verdict as the label, then updates the
history. Every `retrain_every` jobs it refits on everything recorded so far. A job is ranked with the
model fitted before its build, so it never learns from itself or a sibling job.

Cold-start ladder (docs/ARCHITECTURE.md): a test with no history gets the features of a new test, which
the model scores like any other; before the first fit (fewer than `min_failures` failing runs seen), the
ranker falls back to the fast smoothed failure score, the recently-failed heuristic.

Failing runs are rare (0.2-1.4% on the results projects), so `scale_pos_weight` = negatives / positives at
every fit. Ties keep the original order.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from tcp.core.signals.history import HISTORY_FEATURES, TestHistory

DEFAULT_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 1.0,
    "tree_method": "hist",
    "eval_metric": "logloss",
    "n_jobs": 1,  # one thread keeps fits reproducible on a given machine
    "random_state": 0,
}
COLD_START_FEATURE = "ewma_fast"


def xgboost_model(scale_pos_weight: float, params: Mapping[str, Any] | None = None) -> XGBClassifier:
    return XGBClassifier(**{**DEFAULT_PARAMS, **(params or {})}, scale_pos_weight=scale_pos_weight)


class FailureModel:
    """Ranks a job's tests by predicted probability of failing, most likely first."""

    def __init__(
        self,
        name: str = "p_only",
        *,
        retrain_every: int = 50,
        min_failures: int = 10,
        params: Mapping[str, Any] | None = None,
        make_model: Callable[[float, Mapping[str, Any] | None], Any] = xgboost_model,
    ) -> None:
        if retrain_every < 1 or min_failures < 1:
            raise ValueError("retrain_every and min_failures must be at least 1")
        self.name = name
        self.retrain_every = retrain_every
        self.min_failures = min_failures
        self.params = dict(params or {})
        self._make_model = make_model
        self.history = TestHistory()
        self.model: Any = None
        self.fits = 0
        self._features: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._jobs_since_fit = 0
        self._cold = HISTORY_FEATURES.index(COLD_START_FEATURE)

    def predict(self, test_ids: Sequence[str], build_seq: int) -> np.ndarray:
        """P(fail) for tests about to run in `build_seq` (before the first fit: the cold-start score)."""
        x = self.history.features(test_ids, build_seq)
        if self.model is None:
            return x[:, self._cold]
        return self.model.predict_proba(x)[:, 1]

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        p = self.predict(tests["test_id"].tolist(), int(job["build_seq"]))
        return np.lexsort((np.arange(p.size), -p))

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        build_seq = int(jobs["build_seq"].iloc[0])
        if len(runs):
            self._features.append(self.history.features(runs["test_id"].tolist(), build_seq))
            self._labels.append(runs["failed"].to_numpy(dtype=bool))
        self.history.observe(runs, build_seq)
        self._jobs_since_fit += len(jobs)
        if self._jobs_since_fit >= self.retrain_every:
            self._fit()

    def _fit(self) -> None:
        y = np.concatenate(self._labels) if self._labels else np.zeros(0, dtype=bool)
        positives = int(y.sum())
        if positives < self.min_failures:
            return  # not enough failures yet: keep the current model (or the cold start) and try again
        x = np.concatenate(self._features)
        model = self._make_model((y.size - positives) / positives, self.params)
        model.fit(x, y.astype(int))
        self.model = model
        self.fits += 1
        self._jobs_since_fit = 0
