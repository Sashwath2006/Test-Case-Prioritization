"""APFD, APFDc, TTFF and budget recall for one ranked job (Phase 2). Definitions: docs/PLAN.md, "Metrics".

Every function takes the tests of one job in execution order: `failed[k]` says whether the k-th test
to run fails, and `durations[k]` is its duration in seconds. A failure is a failing test class, so the
position TF_i of failure i is the 1-based position of the i-th failing test in the order.

The metrics are undefined for a job without failures; the harness scores only jobs with `has_failure`,
and these functions raise ValueError rather than return a misleading number.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_BUDGETS: tuple[float, ...] = (0.10, 0.25, 0.50)


def _verdicts(failed: Sequence[bool]) -> np.ndarray:
    f = np.asarray(failed, dtype=bool)
    if f.ndim != 1 or f.size == 0:
        raise ValueError("need a non-empty 1-D sequence of verdicts")
    if not f.any():
        raise ValueError("no failing test: APFD-family metrics are undefined for this job")
    return f


def _durations(durations: Sequence[float], n: int) -> np.ndarray:
    t = np.asarray(durations, dtype=float)
    if t.shape != (n,):
        raise ValueError(f"expected {n} durations, got shape {t.shape}")
    if not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("durations must be finite and non-negative")
    if t.sum() <= 0:
        raise ValueError("total duration is zero")
    return t


def failure_positions(failed: Sequence[bool]) -> np.ndarray:
    """1-based positions TF_i of the failing tests, in execution order."""
    return np.flatnonzero(_verdicts(failed)) + 1


def apfd(failed: Sequence[bool]) -> float:
    """APFD = 1 - sum(TF_i) / (n * m) + 1 / (2n)."""
    tf = failure_positions(failed)
    n, m = len(failed), tf.size
    return float(1 - tf.sum() / (n * m) + 1 / (2 * n))


def apfdc(failed: Sequence[bool], durations: Sequence[float]) -> float:
    """Cost-cognizant APFD: sum_i (sum_{j=TF_i..n} t_j - t_{TF_i} / 2) / (m * sum_j t_j)."""
    f = _verdicts(failed)
    t = _durations(durations, f.size)
    idx = np.flatnonzero(f)
    time_left = np.cumsum(t[::-1])[::-1]  # time_left[k] = t[k] + t[k+1] + ... + t[n-1]
    return float((time_left[idx] - t[idx] / 2).sum() / (idx.size * t.sum()))


def ttff(failed: Sequence[bool], durations: Sequence[float]) -> float:
    """Time to first failure: seconds until the first failing test finishes."""
    f = _verdicts(failed)
    t = _durations(durations, f.size)
    return float(np.cumsum(t)[np.argmax(f)])


def budget_recall(failed: Sequence[bool], durations: Sequence[float], fraction: float) -> float:
    """Share of failing tests that finish within `fraction` of the suite's total time."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    f = _verdicts(failed)
    t = _durations(durations, f.size)
    finished_at = np.cumsum(t)[f]
    limit = fraction * t.sum() * (1 + 1e-12)  # tolerate float noise at the boundary
    return float((finished_at <= limit).mean())


def optimal_order(failed: Sequence[bool], durations: Sequence[float]) -> np.ndarray:
    """The ceiling: failing tests first, shortest first, then the rest in their given order. No order
    scores higher on APFD, APFDc, TTFF or budget recall. Needs the verdicts, so it is a reference point
    for results tables, never a ranker."""
    f = np.asarray(failed, dtype=bool)
    t = np.asarray(durations, dtype=float)
    if t.shape != f.shape:
        raise ValueError(f"expected {f.size} durations, got shape {t.shape}")
    position = np.arange(f.size)
    # lexsort sorts by the last key first: failing before passing, then duration (failing only), then position
    return np.lexsort((position, np.where(f, t, 0.0), ~f))


def order_metrics(
    failed: Sequence[bool], durations: Sequence[float], budgets: Sequence[float] = DEFAULT_BUDGETS
) -> dict[str, float]:
    """All metrics for one ranked job, keyed for a results table (recall keys: recall_at_10, ...)."""
    out = {"apfd": apfd(failed), "apfdc": apfdc(failed, durations), "ttff_s": ttff(failed, durations)}
    for b in budgets:
        out[f"recall_at_{round(b * 100)}"] = budget_recall(failed, durations, b)
    return out
