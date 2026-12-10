"""Cost and carbon accounting for E7 (Phase 4): fail-fast savings net of ranker overhead.

Pure `tcp.core` module (no `ingest` or `integrations` imports). Converts fail-fast time saved
(seconds) into runner-minutes, USD, energy (kWh), and emissions (kg CO2e) across low/mid/high
cost scenarios, subtracting per-job inference latency and amortized model retraining overhead
across all scored CI jobs (both passing and failing).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class CostRate:
    """Runner pricing, effective power draw (including PUE), and grid carbon intensity."""

    usd_per_min: float
    watts: float
    gco2_per_kwh: float

    def __post_init__(self) -> None:
        for name, val in (
            ("usd_per_min", self.usd_per_min),
            ("watts", self.watts),
            ("gco2_per_kwh", self.gco2_per_kwh),
        ):
            if not math.isfinite(val) or val < 0:
                raise ValueError(f"{name} must be finite and non-negative, got {val}")


def seconds_to_minutes(seconds: float) -> float:
    return float(seconds) / 60.0


def seconds_to_usd(seconds: float, rate: CostRate) -> float:
    return seconds_to_minutes(seconds) * rate.usd_per_min


def seconds_to_kwh(seconds: float, rate: CostRate) -> float:
    return (rate.watts / 1000.0) * (float(seconds) / 3600.0)


def seconds_to_kg_co2(seconds: float, rate: CostRate) -> float:
    return seconds_to_kwh(seconds, rate) * (rate.gco2_per_kwh / 1000.0)


def convert_seconds(seconds: float, scenarios: Mapping[str, CostRate]) -> dict[str, float]:
    """Convert a duration in seconds (positive or negative) into minutes, USD, and kg CO2e."""
    out: dict[str, float] = {"minutes": seconds_to_minutes(seconds)}
    for label, rate in scenarios.items():
        out[f"usd_{label}"] = seconds_to_usd(seconds, rate)
        out[f"kg_co2_{label}"] = seconds_to_kg_co2(seconds, rate)
    return out


def compute_fail_fast_savings(
    ttff_ranker: Sequence[float] | np.ndarray,
    ttff_original: Sequence[float] | np.ndarray,
    ttff_recently_failed: Sequence[float] | np.ndarray,
    suite_duration: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Aggregate fail-fast time savings (seconds) across failing jobs."""
    r = np.asarray(ttff_ranker, dtype=float)
    o = np.asarray(ttff_original, dtype=float)
    rf = np.asarray(ttff_recently_failed, dtype=float)
    s = np.asarray(suite_duration, dtype=float)
    if r.ndim != 1 or r.size == 0 or not (o.shape == r.shape == rf.shape == s.shape):
        raise ValueError("need non-empty matching 1-D arrays of TTFF and suite durations")

    vs_orig = o - r
    vs_rf = rf - r
    headroom = s - r
    return {
        "n_failing_jobs": int(r.size),
        "ttff_total_s": float(r.sum()),
        "suite_total_s": float(s.sum()),
        "saved_vs_original_s": float(vs_orig.sum()),
        "mean_saved_vs_original_s": float(vs_orig.mean()),
        "saved_vs_rf_s": float(vs_rf.sum()),
        "mean_saved_vs_rf_s": float(vs_rf.mean()),
        "headroom_saved_s": float(headroom.sum()),
        "mean_headroom_saved_s": float(headroom.mean()),
    }


def compute_overhead(
    n_all_jobs: int,
    mean_inference_ms: float,
    *,
    retrain_s_per_fit: float = 0.0,
    retrain_every: int = 50,
) -> dict[str, float]:
    """Total and per-job ranker overhead across all scored CI jobs (passing + failing)."""
    if n_all_jobs < 1:
        raise ValueError(f"n_all_jobs must be at least 1, got {n_all_jobs}")
    if mean_inference_ms < 0 or retrain_s_per_fit < 0:
        raise ValueError("latency and retrain time must be non-negative")
    if retrain_every < 1:
        raise ValueError("retrain_every must be at least 1")

    inference_s_per_job = float(mean_inference_ms) / 1000.0
    retrain_s_per_job = float(retrain_s_per_fit) / float(retrain_every)
    overhead_s_per_job = inference_s_per_job + retrain_s_per_job

    return {
        "n_all_jobs": int(n_all_jobs),
        "inference_s_total": float(n_all_jobs) * inference_s_per_job,
        "retrain_s_total": float(n_all_jobs) * retrain_s_per_job,
        "overhead_s_total": float(n_all_jobs) * overhead_s_per_job,
        "overhead_s_per_job": overhead_s_per_job,
    }


def summarize_net_savings(
    ttff_ranker: Sequence[float] | np.ndarray,
    ttff_original: Sequence[float] | np.ndarray,
    ttff_recently_failed: Sequence[float] | np.ndarray,
    suite_duration: Sequence[float] | np.ndarray,
    *,
    n_all_jobs: int,
    mean_inference_ms: float,
    retrain_s_per_fit: float,
    retrain_every: int,
    scenarios: Mapping[str, CostRate],
) -> dict[str, float]:
    """Compute gross and net fail-fast savings in seconds, runner-minutes, USD, and kg CO2e."""
    ff = compute_fail_fast_savings(ttff_ranker, ttff_original, ttff_recently_failed, suite_duration)
    ov = compute_overhead(
        n_all_jobs,
        mean_inference_ms,
        retrain_s_per_fit=retrain_s_per_fit,
        retrain_every=retrain_every,
    )

    gross_orig_s = ff["saved_vs_original_s"]
    net_orig_s = gross_orig_s - ov["overhead_s_total"]
    mean_saved = ff["mean_saved_vs_original_s"]
    breakeven_fail_rate = ov["overhead_s_per_job"] / mean_saved if mean_saved > 0.0 else float("inf")

    out: dict[str, float] = {
        **ff,
        **ov,
        "net_vs_original_s": float(net_orig_s),
        "observed_fail_rate": float(ff["n_failing_jobs"]) / float(n_all_jobs),
        "breakeven_fail_rate": float(breakeven_fail_rate),
    }

    for prefix, sec in (
        ("gross_orig", gross_orig_s),
        ("gross_rf", ff["saved_vs_rf_s"]),
        ("headroom", ff["headroom_saved_s"]),
        ("overhead", ov["overhead_s_total"]),
        ("net_orig", net_orig_s),
    ):
        for k, v in convert_seconds(sec, scenarios).items():
            out[f"{prefix}_{k}"] = v

    return out
