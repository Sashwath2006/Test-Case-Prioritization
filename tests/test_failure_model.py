import numpy as np
import pytest

from synthetic import make_project
from tcp.core.eval.baselines import RecentlyFailed
from tcp.core.eval.harness import replay
from tcp.core.models.failure_model import FailureModel, xgboost_model


def alternating(n_builds=100):
    """One job per build over tests T0-T5. T4 fails in odd builds, T5 in even ones, so whichever failed
    last time passes now. Recently-failed always puts the wrong one first; the history features
    (last_failed, fail_streak) make the pattern learnable."""
    builds = []
    for b in range(n_builds):
        verdicts = [False] * 4 + [b % 2 == 1, b % 2 == 0]
        builds.append([[(f"T{k}", f, 1.0) for k, f in enumerate(verdicts)]])
    return make_project(builds)


def test_the_model_learns_what_recently_failed_misses():
    jobs, runs = alternating()
    model = FailureModel(retrain_every=10, min_failures=10)
    p_only = replay(model, jobs, runs)
    rf = replay(RecentlyFailed(), jobs, runs)
    assert rf["apfd"].mean() == pytest.approx(1 - 2 / 6 + 1 / 12)  # the failing test always second
    assert p_only["apfd"].mean() == pytest.approx(1 - 1 / 6 + 1 / 12)  # and first with the model
    assert model.fits == 10  # every 10 jobs from the 10th on: builds 0-99 are observed


def test_before_the_first_fit_it_is_recently_failed():
    jobs, runs = alternating(30)
    cold = replay(FailureModel(min_failures=1000), jobs, runs, split="all")
    rf = replay(RecentlyFailed(), jobs, runs, split="all")
    np.testing.assert_allclose(cold["apfd"], rf["apfd"])


class SpyFactory:
    def __init__(self):
        self.weights = []

    def __call__(self, scale_pos_weight, params):
        self.weights.append(scale_pos_weight)
        return xgboost_model(scale_pos_weight, params)


def test_fits_weight_the_rare_failures():
    jobs, runs = alternating(20)
    spy = SpyFactory()
    model = FailureModel(retrain_every=10, min_failures=10, make_model=spy, params={"n_estimators": 5})
    replay(model, jobs, runs, split="all")
    # 10 jobs x 6 runs = 60 rows, 10 failing -> 50 / 10; then 120 rows, 20 failing -> 100 / 20
    assert spy.weights == [5.0, 5.0]
    assert model.model.get_params()["n_estimators"] == 5


def test_arguments_are_checked():
    with pytest.raises(ValueError):
        FailureModel(retrain_every=0)
