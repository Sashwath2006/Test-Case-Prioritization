"""Statistics for comparing two rankers on the same jobs (Gate 2, E2): Wilcoxon signed-rank test and
Vargha-Delaney A12 effect size.

A12 is the probability that a job scored by ranker A beats one scored by B (ties count half): 0.5 means
no difference. Magnitudes follow Vargha and Delaney (2000): |A12 - 0.5| below 0.06 negligible, below 0.14
small, below 0.21 medium, otherwise large.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import rankdata, wilcoxon

A12_THRESHOLDS: tuple[tuple[float, str], ...] = ((0.06, "negligible"), (0.14, "small"), (0.21, "medium"))


def a12(a: Sequence[float], b: Sequence[float]) -> float:
    """Vargha-Delaney A12: P(A > B) + 0.5 * P(A = B), for independent draws from the two samples."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.size == 0 or y.size == 0:
        raise ValueError("A12 needs two non-empty samples")
    ranks = rankdata(np.concatenate([x, y]))
    return float((ranks[: x.size].sum() / x.size - (x.size + 1) / 2) / y.size)


def a12_magnitude(value: float) -> str:
    gap = abs(value - 0.5)
    return next((label for limit, label in A12_THRESHOLDS if gap < limit), "large")


def compare(a: Sequence[float], b: Sequence[float]) -> dict[str, float | int | str]:
    """Paired comparison of A against B on the same jobs (A[k] and B[k] belong to one job).
    p is the two-sided Wilcoxon signed-rank p-value, ignoring jobs where both score the same
    (1.0 when they never differ)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or x.size == 0:
        raise ValueError("need two non-empty paired samples of the same length")
    diff = x - y
    differ = np.abs(diff) > 1e-12
    p = float(wilcoxon(x[differ], y[differ]).pvalue) if differ.sum() > 0 else 1.0
    effect = a12(x, y)
    return {
        "jobs": int(x.size),
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "mean_diff": float(diff.mean()),
        "wins": int((diff > 1e-12).sum()),
        "losses": int((diff < -1e-12).sum()),
        "p": p,
        "a12": effect,
        "magnitude": a12_magnitude(effect),
    }
