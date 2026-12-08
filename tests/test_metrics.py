"""APFD, APFDc, TTFF and budget recall against examples worked by hand.

Example A: 5 tests, the 2nd and 4th fail; durations 1, 2, 3, 4, 10 s (total T = 20 s).
  TF = (2, 4), n = 5, m = 2
  APFD  = 1 - (2 + 4) / (5 * 2) + 1 / (2 * 5) = 1 - 0.6 + 0.1                = 0.5
  APFDc: failure at 2 -> (2 + 3 + 4 + 10) - 2 / 2 = 18
         failure at 4 -> (4 + 10) - 4 / 2         = 12
         (18 + 12) / (2 * 20)                                                  = 0.75
  TTFF  = 1 + 2                                                                = 3 s
  The failing tests finish at 3 s and 10 s, so recall within
         10% (2 s) = 0/2,  25% (5 s) = 1/2,  50% (10 s) = 2/2

Example B: 4 tests of 1 s each, one failure, run first or last.
  first: APFD = 1 - 1/4 + 1/8 = 0.875,  APFDc = (4 - 0.5) / 4 = 0.875,  TTFF = 1 s
  last:  APFD = 1 - 4/4 + 1/8 = 0.125,  APFDc = (1 - 0.5) / 4 = 0.125,  TTFF = 4 s
"""

import numpy as np
import pytest

from tcp.core.eval.metrics import (
    apfd,
    apfdc,
    budget_recall,
    failure_positions,
    optimal_order,
    order_metrics,
    ttff,
)

A_FAILED = [False, True, False, True, False]
A_DURATIONS = [1, 2, 3, 4, 10]


def test_example_a_worked_by_hand():
    assert failure_positions(A_FAILED).tolist() == [2, 4]
    assert apfd(A_FAILED) == pytest.approx(0.5)
    assert apfdc(A_FAILED, A_DURATIONS) == pytest.approx(0.75)
    assert ttff(A_FAILED, A_DURATIONS) == pytest.approx(3.0)
    assert budget_recall(A_FAILED, A_DURATIONS, 0.10) == 0.0
    assert budget_recall(A_FAILED, A_DURATIONS, 0.25) == 0.5
    assert budget_recall(A_FAILED, A_DURATIONS, 0.50) == 1.0  # boundary: finishing at exactly 10 s counts


def test_example_b_best_and_worst_order():
    first, last = [True, False, False, False], [False, False, False, True]
    ones = [1, 1, 1, 1]
    assert apfd(first) == pytest.approx(0.875)
    assert apfdc(first, ones) == pytest.approx(0.875)
    assert ttff(first, ones) == pytest.approx(1.0)
    assert apfd(last) == pytest.approx(0.125)
    assert apfdc(last, ones) == pytest.approx(0.125)
    assert ttff(last, ones) == pytest.approx(4.0)


def test_apfdc_equals_apfd_when_all_tests_cost_the_same():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(1, 30))
        failed = rng.random(n) < 0.3
        failed[rng.integers(n)] = True
        assert apfdc(failed, np.full(n, 2.5)) == pytest.approx(apfd(failed))


def test_apfdc_rewards_putting_the_cheap_failing_test_first():
    # same positions, but the failing test is cheap in one order and expensive in the other
    cheap_first = apfdc([True, False], [1, 10])
    slow_first = apfdc([True, False], [10, 1])
    assert cheap_first > slow_first
    assert apfd([True, False]) == pytest.approx(0.75)  # APFD cannot tell the two apart


def test_order_metrics_collects_everything():
    out = order_metrics(A_FAILED, A_DURATIONS)
    assert out == pytest.approx(
        {
            "apfd": 0.5,
            "apfdc": 0.75,
            "ttff_s": 3.0,
            "recall_at_10": 0.0,
            "recall_at_25": 0.5,
            "recall_at_50": 1.0,
        }
    )


@pytest.mark.parametrize(
    ("failed", "durations", "message"),
    [
        ([False, False], [1, 1], "no failing test"),
        ([], [], "non-empty"),
        ([True, False], [1], "expected 2 durations"),
        ([True, False], [1, -1], "non-negative"),
        ([True, False], [0, 0], "total duration is zero"),
    ],
)
def test_invalid_input_is_rejected(failed, durations, message):
    with pytest.raises(ValueError, match=message):
        order_metrics(failed, durations)


def test_budget_fraction_must_be_a_share():
    with pytest.raises(ValueError, match="fraction"):
        budget_recall(A_FAILED, A_DURATIONS, 0)
    with pytest.raises(ValueError, match="fraction"):
        budget_recall(A_FAILED, A_DURATIONS, 1.5)


def test_optimal_order_beats_every_other_order():
    """Brute force over all 120 orders of example A: none scores higher than optimal_order."""
    from itertools import permutations

    failed, durations = np.array(A_FAILED), np.array(A_DURATIONS, dtype=float)
    best = optimal_order(failed, durations)
    assert best.tolist() == [1, 3, 0, 2, 4]  # failing tests first, shortest first, then the rest
    top = order_metrics(failed[best], durations[best])
    for perm in permutations(range(5)):
        p = list(perm)
        m = order_metrics(failed[p], durations[p])
        assert m["apfd"] <= top["apfd"] + 1e-12
        assert m["apfdc"] <= top["apfdc"] + 1e-12
        assert m["ttff_s"] >= top["ttff_s"] - 1e-12
        for key in ("recall_at_10", "recall_at_25", "recall_at_50"):
            assert m[key] <= top[key] + 1e-12
