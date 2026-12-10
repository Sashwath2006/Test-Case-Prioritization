"""Formula fusion (Phase 3): score = alpha * log P + beta * log(eps + R) - gamma * log C.

Supports modular ablations (P, P+R, P+C, P+R+C) through one `FusionRanker` implementation,
per-test term breakdowns for explainability, deterministic tie-breaking, and validation-only
weight tuning without touching the test split.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from tcp.core.eval.harness import DEFAULT_FRACTIONS, MIN_TESTS, assign_splits, eligible
from tcp.core.eval.metrics import apfd, apfdc, ttff
from tcp.core.models.failure_model import FailureModel
from tcp.core.schema import MIN_DURATION_S
from tcp.core.signals.change import TestChange
from tcp.core.signals.cost import TestCost

DEFAULT_P_FLOOR = 1e-6
DEFAULT_EPS = 1e-3
DEFAULT_WEIGHT_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_EPS_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2)


class ChangeContextProvider(Protocol):
    """Point-in-time diff tokens, test paths, and test token counts keyed by `commit_sha`."""

    def diff_tokens(self, commit_sha: str) -> Sequence[str] | Mapping[str, int]: ...

    def test_paths(self, commit_sha: str) -> Mapping[str, str]: ...

    def test_token_counts(self, commit_sha: str) -> Mapping[str, Mapping[str, int]]: ...


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """Weights and smoothing constant for `alpha*log(P) + beta*log(eps + R) - gamma*log(C)`."""

    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    eps: float = DEFAULT_EPS

    def __post_init__(self) -> None:
        for name, val in (
            ("alpha", self.alpha),
            ("beta", self.beta),
            ("gamma", self.gamma),
            ("eps", self.eps),
        ):
            if not np.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if self.alpha < 0 or self.beta < 0 or self.gamma < 0:
            raise ValueError("alpha, beta, and gamma must be non-negative")
        if self.eps <= 0:
            raise ValueError(f"eps must be strictly positive, got {self.eps}")


@dataclass(frozen=True, slots=True)
class FusionBreakdown:
    """Fused score alongside raw signals and weighted log-term contributions per test."""

    score: np.ndarray
    p_term: np.ndarray
    r_term: np.ndarray
    c_term: np.ndarray
    p: np.ndarray
    r: np.ndarray
    c: np.ndarray


@dataclass(frozen=True, slots=True)
class ValidationRecord:
    """Precomputed validation-split signals and outcomes for one eligible job."""

    job_id: int
    build_seq: int
    p: np.ndarray
    r: np.ndarray
    c: np.ndarray
    failed: np.ndarray
    durations: np.ndarray


def fuse_scores(
    p: Sequence[float] | np.ndarray,
    r: Sequence[float] | np.ndarray,
    c: Sequence[float] | np.ndarray,
    weights: FusionWeights,
    *,
    p_floor: float = DEFAULT_P_FLOOR,
) -> FusionBreakdown:
    """Compute `alpha * log(P) + beta * log(eps + R) - gamma * log(C)` safely.

    Non-finite values are replaced with safe defaults (`p_floor`, `0.0`, `1.0`) *before* clipping
    because `np.clip(np.nan, lo, hi)` preserves `NaN`.
    """
    if not np.isfinite(p_floor) or not 0.0 < p_floor <= 1.0:
        raise ValueError(f"p_floor must be in (0, 1], got {p_floor}")

    p_raw = np.asarray(p, dtype=float)
    r_raw = np.asarray(r, dtype=float)
    c_raw = np.asarray(c, dtype=float)
    if p_raw.ndim != 1 or r_raw.shape != p_raw.shape or c_raw.shape != p_raw.shape:
        raise ValueError(
            f"p, r, c must be matching 1-D arrays, got {p_raw.shape}, {r_raw.shape}, {c_raw.shape}"
        )

    p_clean = np.where(np.isfinite(p_raw), p_raw, p_floor)
    r_clean = np.where(np.isfinite(r_raw), r_raw, 0.0)
    c_clean = np.where(np.isfinite(c_raw), c_raw, 1.0)

    p_safe = np.clip(p_clean, p_floor, 1.0)
    r_safe = np.clip(r_clean, 0.0, 1.0)
    c_safe = np.maximum(c_clean, MIN_DURATION_S)

    zeros = np.zeros_like(p_safe)
    p_term = weights.alpha * np.log(p_safe) if weights.alpha != 0.0 else zeros.copy()
    r_term = weights.beta * np.log(weights.eps + r_safe) if weights.beta != 0.0 else zeros.copy()
    c_term = -weights.gamma * np.log(c_safe) if weights.gamma != 0.0 else zeros.copy()
    score = p_term + r_term + c_term

    return FusionBreakdown(
        score=score,
        p_term=p_term,
        r_term=r_term,
        c_term=c_term,
        p=p_safe,
        r=r_safe,
        c=c_safe,
    )


def rank_by_score(score: Sequence[float] | np.ndarray) -> np.ndarray:
    """Descending score order with deterministic tie-breaking by original input position."""
    s = np.asarray(score, dtype=float)
    return np.lexsort((np.arange(s.size), -s))


class FusionRanker:
    """Harness-compatible Ranker fusing FailureModel (P), TestChange (R), and TestCost (C)."""

    def __init__(
        self,
        name: str = "fusion",
        *,
        weights: FusionWeights | None = None,
        failure_model: FailureModel | None = None,
        change_signal: TestChange | None = None,
        cost_signal: TestCost | None = None,
        change_context: ChangeContextProvider | None = None,
        cost_stat: str = "median_last_5",
        p_floor: float = DEFAULT_P_FLOOR,
    ) -> None:
        self.name = name
        self.weights = weights if weights is not None else FusionWeights()
        self.failure_model = failure_model if failure_model is not None else FailureModel()
        self.change_signal = change_signal if change_signal is not None else TestChange()
        self.cost_signal = cost_signal if cost_signal is not None else TestCost()
        self.change_context = change_context
        self.cost_stat = cost_stat
        self.p_floor = float(p_floor)
        self.last_breakdown: FusionBreakdown | None = None

    def score_details(self, job: Mapping[str, Any], tests: pd.DataFrame) -> FusionBreakdown:
        """Compute raw signals, log-term breakdown, and fused scores for a job's tests."""
        test_ids = tests["test_id"].tolist()
        build_seq = int(job["build_seq"])
        n = len(test_ids)

        if self.weights.alpha != 0.0:
            p = self.failure_model.predict(test_ids, build_seq)
        else:
            p = np.ones(n, dtype=float)

        if self.weights.beta != 0.0:
            sha = str(job["commit_sha"])
            ctx = self.change_context
            r = self.change_signal.score(
                job,
                test_ids,
                diff_tokens=ctx.diff_tokens(sha) if ctx is not None else None,
                test_paths=ctx.test_paths(sha) if ctx is not None else None,
                test_token_counts=ctx.test_token_counts(sha) if ctx is not None else None,
            )
        else:
            r = np.zeros(n, dtype=float)

        if self.weights.gamma != 0.0:
            c = self.cost_signal.estimate(test_ids, build_seq, stat=self.cost_stat)
        else:
            c = np.ones(n, dtype=float)

        breakdown = fuse_scores(p, r, c, self.weights, p_floor=self.p_floor)
        self.last_breakdown = breakdown
        return breakdown

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> np.ndarray:
        """Execution order as row positions into `tests`, breaking ties by original position."""
        breakdown = self.score_details(job, tests)
        return rank_by_score(breakdown.score)

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        """Update P, R, and C state once per finished build."""
        if len(jobs) == 0:
            return
        build_seq = int(jobs["build_seq"].iloc[0])
        self.failure_model.observe(jobs, runs)
        self.change_signal.observe(jobs, runs)
        self.cost_signal.observe(runs, build_seq)


def collect_validation_signals(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    failure_model: FailureModel | None = None,
    change_signal: TestChange | None = None,
    cost_signal: TestCost | None = None,
    change_context: ChangeContextProvider | None = None,
    cost_stat: str = "median_last_5",
    split_by: str = "eligible",
    min_tests: int = MIN_TESTS,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
) -> list[ValidationRecord]:
    """Replay `train` + `validation` builds once to collect validation-only `(P, R, C)` signals.

    Never reads or scores any job in the `test` split.
    """
    jobs_sorted = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(jobs_sorted, fractions, split_by=split_by, min_tests=min_tests)
    val_scored = (labels == "validation") & eligible(jobs_sorted, min_tests)
    if not val_scored.any():
        return []

    last_val_build = int(jobs_sorted.loc[val_scored, "build_seq"].max())
    runs_filtered = runs[runs["job_id"].isin(jobs_sorted["job_id"])].sort_values(["job_id", "orig_index"])
    runs_of = dict(tuple(runs_filtered.groupby("job_id", sort=False)))
    build_of_run = runs_filtered["job_id"].map(
        dict(zip(jobs_sorted["job_id"], jobs_sorted["build_seq"], strict=True))
    )
    runs_of_build = dict(tuple(runs_filtered.groupby(build_of_run, sort=False)))
    empty_runs = runs_filtered.iloc[:0]

    p_model = failure_model if failure_model is not None else FailureModel()
    r_signal = change_signal if change_signal is not None else TestChange()
    c_signal = cost_signal if cost_signal is not None else TestCost()

    records: list[ValidationRecord] = []
    scored_at = val_scored.to_numpy()

    for build_seq, build in jobs_sorted.groupby("build_seq", sort=True):
        b_int = int(build_seq)
        if b_int > last_val_build:
            break
        for i in build.index[scored_at[build.index]]:
            job = jobs_sorted.loc[i].to_dict()
            j_runs = runs_of[job["job_id"]]
            test_ids = j_runs["test_id"].tolist()
            sha = str(job["commit_sha"])

            p = p_model.predict(test_ids, b_int)
            r = r_signal.score(
                job,
                test_ids,
                diff_tokens=change_context.diff_tokens(sha) if change_context is not None else None,
                test_paths=change_context.test_paths(sha) if change_context is not None else None,
                test_token_counts=(
                    change_context.test_token_counts(sha) if change_context is not None else None
                ),
            )
            c = c_signal.estimate(test_ids, b_int, stat=cost_stat)
            records.append(
                ValidationRecord(
                    job_id=int(job["job_id"]),
                    build_seq=b_int,
                    p=np.asarray(p, dtype=float),
                    r=np.asarray(r, dtype=float),
                    c=np.asarray(c, dtype=float),
                    failed=j_runs["failed"].to_numpy(dtype=bool),
                    durations=j_runs["duration_s"].to_numpy(dtype=float),
                )
            )
        b_runs = runs_of_build.get(b_int, empty_runs)
        p_model.observe(build, b_runs)
        r_signal.observe(build, b_runs)
        c_signal.observe(b_runs, b_int)

    return records


def tune_fusion_weights(
    records: Sequence[ValidationRecord],
    *,
    betas: Sequence[float] = DEFAULT_WEIGHT_GRID,
    gammas: Sequence[float] = (0.0,),
    eps_values: Sequence[float] = (DEFAULT_EPS,),
    alpha: float = 1.0,
    metric: str = "apfdc",
    p_floor: float = DEFAULT_P_FLOOR,
) -> tuple[FusionWeights, pd.DataFrame]:
    """Grid-search `(beta, gamma, eps)` strictly over validation records.

    Returns `(best_weights, grid_results_df)` sorted best-first by `metric` (mean validation APFDc
    by default, with mean APFD as secondary tie-breaker).
    """
    if not records:
        raise ValueError("need at least one ValidationRecord to tune fusion weights")
    if metric not in ("apfdc", "apfd"):
        raise ValueError(f"metric must be 'apfdc' or 'apfd', got {metric!r}")

    rows: list[dict[str, float]] = []
    for beta in betas:
        for gamma in gammas:
            for eps in eps_values:
                weights = FusionWeights(alpha=alpha, beta=float(beta), gamma=float(gamma), eps=float(eps))
                apfdc_vals = []
                apfd_vals = []
                ttff_vals = []
                for rec in records:
                    breakdown = fuse_scores(rec.p, rec.r, rec.c, weights, p_floor=p_floor)
                    order = rank_by_score(breakdown.score)
                    f_ord = rec.failed[order]
                    d_ord = rec.durations[order]
                    apfdc_vals.append(apfdc(f_ord, d_ord))
                    apfd_vals.append(apfd(f_ord))
                    ttff_vals.append(ttff(f_ord, d_ord))
                rows.append(
                    {
                        "alpha": float(alpha),
                        "beta": float(beta),
                        "gamma": float(gamma),
                        "eps": float(eps),
                        "val_apfdc": float(np.mean(apfdc_vals)),
                        "val_apfd": float(np.mean(apfd_vals)),
                        "val_ttff_s": float(np.mean(ttff_vals)),
                    }
                )

    table = pd.DataFrame(rows)
    secondary = "val_apfd" if metric == "apfdc" else "val_apfdc"
    primary = f"val_{metric}"
    table = table.sort_values(
        by=[primary, secondary, "beta", "gamma", "eps"],
        ascending=[False, False, True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    best_row = table.iloc[0]
    best = FusionWeights(
        alpha=float(best_row["alpha"]),
        beta=float(best_row["beta"]),
        gamma=float(best_row["gamma"]),
        eps=float(best_row["eps"]),
    )
    return best, table
