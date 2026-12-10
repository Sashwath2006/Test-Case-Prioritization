"""E7 (Phase 4): fail-fast CI time, money, and CO2 savings net of ranker overhead.

Reads E1/E2 per-job TTFFs and mean inference latency (`results/e2_ablation.csv`), computes
per-job suite durations from `data/processed/<project>/test_runs.parquet`, benchmarks actual
XGBoost retraining time per fit on each project's test-window training data, and converts gross
and net fail-fast savings into runner-minutes, USD, and kg CO2e using `configs/cost.yaml`.

Usage:
  python experiments/e7_cost.py
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.eval.budget import CostRate, summarize_net_savings  # noqa: E402
from tcp.core.eval.harness import DEFAULT_FRACTIONS, assign_splits  # noqa: E402
from tcp.core.models.failure_model import FailureModel  # noqa: E402
from tcp.core.signals.history import HISTORY_FEATURES, history_features  # noqa: E402


def load_cost_scenarios(cost_yaml: Path) -> dict[str, CostRate]:
    data = yaml.safe_load(cost_yaml.read_text())["scenarios"]
    return {
        str(name): CostRate(
            usd_per_min=float(vals["usd_per_min"]),
            watts=float(vals["watts"]),
            gco2_per_kwh=float(vals["gco2_per_kwh"]),
        )
        for name, vals in data.items()
    }


def benchmark_retrain_seconds(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    fm_cfg: Mapping[str, Any],
    split_by: str,
    min_tests: int,
) -> float:
    """Measure average seconds per XGBoost fit across test-window training sizes."""
    jobs_sorted = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(jobs_sorted, DEFAULT_FRACTIONS, split_by=split_by, min_tests=min_tests)
    test_builds = jobs_sorted.loc[labels == "test", "build_seq"]
    if test_builds.empty:
        return 0.0
    b_start = int(test_builds.min())
    b_end = int(test_builds.max())
    b_mid = (b_start + b_end) // 2

    feats = history_features(jobs_sorted, runs)
    build_of = dict(zip(jobs_sorted["job_id"], jobs_sorted["build_seq"], strict=True))
    run_build = runs["job_id"].map(build_of)
    x_all = feats[list(HISTORY_FEATURES)].to_numpy(dtype=float)
    y_all = runs["failed"].to_numpy(dtype=bool)

    fit_times: list[float] = []
    for cutoff in (b_start, b_mid, b_end):
        mask = (run_build < cutoff).to_numpy()
        y_sub = y_all[mask]
        pos = int(y_sub.sum())
        if pos < int(fm_cfg["min_failures"]):
            continue
        x_sub = x_all[mask]
        model = FailureModel(**fm_cfg)._make_model((y_sub.size - pos) / pos, {})
        t0 = time.perf_counter()
        model.fit(x_sub, y_sub.astype(int))
        fit_times.append(time.perf_counter() - t0)
    return float(np.mean(fit_times)) if fit_times else 0.0


def evaluate_project_cost(
    project: str,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    e1_pj: pd.DataFrame,
    e2_pj: pd.DataFrame,
    e2_summary: pd.DataFrame,
    scenarios: Mapping[str, CostRate],
    *,
    cfg: Mapping[str, Any],
    retrain_s_per_fit: float,
) -> pd.DataFrame:
    """Compute E7 gross and net savings rows for `project` across rankers and subsets."""
    split_by = str(cfg["split_by"])
    min_tests = int(cfg["min_tests"])
    retrain_every = int(cfg["failure_model"]["retrain_every"])
    ml_rankers = set(cfg["ml_rankers"])

    labels = assign_splits(
        jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True),
        DEFAULT_FRACTIONS,
        split_by=split_by,
        min_tests=min_tests,
    )
    n_all_test_jobs = int((labels == "test").sum())
    suite_by_job = runs.groupby("job_id")["duration_s"].sum()

    e1_orig = e1_pj[(e1_pj["project"] == project) & (e1_pj["ranker"] == "original")].set_index("job_id")
    e2_p = e2_pj[e2_pj["project"] == project]
    e2_rf = e2_p[e2_p["ranker"] == "recently_failed"].set_index("job_id")

    lat_lookup = e2_summary[
        (e2_summary["project"] == project) & (e2_summary["subset"] == "failing")
    ].set_index("ranker")["mean_latency_ms"]

    rows: list[dict[str, Any]] = []
    for ranker in cfg["rankers"]:
        r_df = e2_p[e2_p["ranker"] == ranker].set_index("job_id")
        if r_df.empty:
            continue
        is_ml = ranker in ml_rankers
        mean_ms = float(lat_lookup.get(ranker, 0.0)) if ranker != "optimal" else 0.0
        if np.isnan(mean_ms):
            mean_ms = 0.0
        retrain_s = retrain_s_per_fit if is_ml else 0.0

        for subset, mask in (
            ("failing", pd.Series(True, index=r_df.index)),
            ("offenders", r_df["is_offender"].astype(bool)),
        ):
            sub_ids = r_df.index[mask]
            if len(sub_ids) == 0:
                continue
            stats = summarize_net_savings(
                r_df.loc[sub_ids, "ttff_s"].to_numpy(dtype=float),
                e1_orig.loc[sub_ids, "ttff_s"].to_numpy(dtype=float),
                e2_rf.loc[sub_ids, "ttff_s"].to_numpy(dtype=float),
                suite_by_job.loc[sub_ids].to_numpy(dtype=float),
                n_all_jobs=n_all_test_jobs,
                mean_inference_ms=mean_ms,
                retrain_s_per_fit=retrain_s,
                retrain_every=retrain_every,
                scenarios=scenarios,
            )
            rows.append(
                {
                    "project": project,
                    "subset": subset,
                    "ranker": ranker,
                    "mean_inference_ms": mean_ms,
                    "retrain_s_per_fit": retrain_s,
                    **stats,
                }
            )
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).to_numpy():
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(df: pd.DataFrame, scenarios: Mapping[str, CostRate], projects: Sequence[str]) -> str:
    lines = [
        "# E7: Fail-Fast CI Cost, Money, and CO2 Savings",
        "",
        "Generated by `experiments/e7_cost.py` from `configs/experiments/e7.yaml` and "
        "`configs/cost.yaml`. Fail-fast savings compare against **original CI order** (and "
        "**recently_failed**) across the test window. Ranker overhead charges inference latency plus "
        "amortized XGBoost retraining time across **all** test-split jobs (passing + failing).",
        "",
        "## Conversion Scenarios (`configs/cost.yaml`)",
        "",
        _md_table(
            pd.DataFrame(
                [
                    {
                        "scenario": name,
                        "USD / min": r.usd_per_min,
                        "Power (W, incl. PUE)": r.watts,
                        "Grid (gCO2e / kWh)": r.gco2_per_kwh,
                    }
                    for name, r in scenarios.items()
                ]
            )
        ),
        "",
    ]

    failing = df[df["subset"] == "failing"]
    for project in projects:
        sub = failing[failing["project"] == project]
        if sub.empty:
            continue
        n_all = int(sub["n_all_jobs"].iloc[0])
        n_fail = int(sub["n_failing_jobs"].iloc[0])
        retrain_s = float(sub["retrain_s_per_fit"].max())
        lines += [
            f"## {project} ({n_fail} failing / {n_all} total test-split jobs, "
            f"XGBoost fit = {retrain_s:.2f} s)",
            "",
        ]
        tbl = pd.DataFrame(
            {
                "ranker": sub["ranker"],
                "gross vs orig (min)": sub["gross_orig_minutes"].round(1),
                "gross vs RF (min)": sub["gross_rf_minutes"].round(1),
                "overhead (min)": sub["overhead_minutes"].round(2),
                "net vs orig (min)": sub["net_orig_minutes"].round(1),
                "net USD (low / mid / high)": sub.apply(
                    lambda r: (
                        f"${r['net_orig_usd_low']:.2f} / ${r['net_orig_usd_mid']:.2f} / "
                        f"${r['net_orig_usd_high']:.2f}"
                    ),
                    axis=1,
                ),
                "net kg CO2e (low / mid / high)": sub.apply(
                    lambda r: (
                        f"{r['net_orig_kg_co2_low']:.4f} / {r['net_orig_kg_co2_mid']:.4f} / "
                        f"{r['net_orig_kg_co2_high']:.4f}"
                    ),
                    axis=1,
                ),
                "break-even fail %": sub["breakeven_fail_rate"].map(
                    lambda x: f"{x * 100:.3f}%" if np.isfinite(x) else "n/a"
                ),
            }
        )
        lines += [_md_table(tbl), ""]

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/e7.yaml")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e7_cost.md")
    ap.add_argument("--projects", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    projects = args.projects or cfg["projects"]
    scenarios = load_cost_scenarios(ROOT / cfg["cost_config"])
    e1_pj = pd.read_parquet(ROOT / cfg["e1_per_job"])
    e2_pj = pd.read_parquet(ROOT / cfg["e2_per_job"])
    e2_summary = pd.read_csv(ROOT / cfg["e2_summary_csv"])

    parts: list[pd.DataFrame] = []
    for p in projects:
        jobs = pd.read_parquet(args.processed / p / "jobs.parquet")
        runs = pd.read_parquet(args.processed / p / "test_runs.parquet")
        retrain_s = benchmark_retrain_seconds(
            jobs,
            runs,
            fm_cfg=cfg["failure_model"],
            split_by=cfg["split_by"],
            min_tests=int(cfg["min_tests"]),
        )
        df_p = evaluate_project_cost(
            p,
            jobs,
            runs,
            e1_pj,
            e2_pj,
            e2_summary,
            scenarios,
            cfg=cfg,
            retrain_s_per_fit=retrain_s,
        )
        parts.append(df_p)
        print(f"{p}: retrain={retrain_s:.3f}s/fit, {len(df_p)} rows", flush=True)

    result = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.6f")
    args.out.write_text(render_markdown(result, scenarios, projects))
    print(f"wrote {args.out} and {args.out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
