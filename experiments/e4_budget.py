"""E4 (Phase 4): budget recall curves across 5%..100% suite time -> results/e4_budget.{csv,md} + figure.

Runs a single leakage-safe temporal pass per project (sharing FailureModel, TestChange, TestCost, and
RecentlyFailed observations across rankers so XGBoost fits only once per project), evaluates all
methods at every time budget fraction using the validation-tuned weights from E2, checks parity at
10/25/50% against E2, and saves a multi-panel colorblind-safe curve to `report/figures/e4_budget.png`.

Usage:
  python experiments/e4_budget.py
  python experiments/e4_budget.py --projects okhttp cloudify titan
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.eval.baselines import OriginalOrder, RandomOrder, RecentlyFailed  # noqa: E402
from tcp.core.eval.harness import DEFAULT_FRACTIONS, assign_splits, eligible  # noqa: E402
from tcp.core.eval.metrics import budget_recall, optimal_order  # noqa: E402
from tcp.core.fusion.engine import FusionWeights, fuse_scores, rank_by_score  # noqa: E402
from tcp.core.models.failure_model import FailureModel  # noqa: E402
from tcp.core.signals.change import TestChange  # noqa: E402
from tcp.core.signals.cost import TestCost  # noqa: E402
from tcp.ingest.change_context import load_change_context  # noqa: E402
from tcp.ingest.rtptorrent import repo_path  # noqa: E402

RANKER_ORDER: tuple[str, ...] = (
    "original",
    "random",
    "recently_failed",
    "p_only",
    "p_r",
    "p_c",
    "p_r_c",
    "optimal",
)

PLOT_STYLES: dict[str, dict[str, Any]] = {
    "optimal": {"label": "Optimal ceiling", "color": "#4D4D4D", "ls": "--", "lw": 1.6, "marker": None},
    "p_r_c": {"label": "P + R + C (fused)", "color": "#D55E00", "ls": "-", "lw": 2.4, "marker": "o"},
    "p_r": {"label": "P + R", "color": "#0072B2", "ls": "-", "lw": 2.0, "marker": "s"},
    "p_c": {"label": "P + C", "color": "#009E73", "ls": "-.", "lw": 1.8, "marker": "^"},
    "p_only": {"label": "P only (XGBoost)", "color": "#CC79A7", "ls": ":", "lw": 2.0, "marker": "D"},
    "recently_failed": {"label": "Recently failed", "color": "#E69F00", "ls": "--", "lw": 1.8, "marker": "v"},
    "random": {"label": "Random (10 seeds)", "color": "#999999", "ls": ":", "lw": 1.4, "marker": None},
    "original": {"label": "Original CI order", "color": "#000000", "ls": "-.", "lw": 1.3, "marker": None},
}


def load_tuned_weights(weights_csv: Path, default_eps: float) -> dict[tuple[str, str], FusionWeights]:
    """Load validation-tuned (alpha, beta, gamma, eps) per (project, ranker) from E2."""
    df = pd.read_csv(weights_csv)
    out: dict[tuple[str, str], FusionWeights] = {}
    for row in df.itertuples(index=False):
        out[(str(row.project), str(row.ranker))] = FusionWeights(
            alpha=float(row.alpha),
            beta=float(row.beta),
            gamma=float(row.gamma),
            eps=float(row.eps) if pd.notna(row.eps) else default_eps,
        )
    return out


def compute_project_budget_curves(
    project: str,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    change_context: Any,
    weights_by_arm: Mapping[str, FusionWeights],
    cfg: Mapping[str, Any],
    split_by: str,
) -> pd.DataFrame:
    """Single-pass temporal replay collecting budget recall across all budgets for `project`."""
    budgets = [float(b) for b in cfg["budgets"]]
    min_tests = int(cfg["min_tests"])
    n_seeds = int(cfg["random_seeds"])
    cost_stat = str(cfg["cost_stat"])
    default_eps = float(cfg["default_eps"])

    jobs_sorted = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(jobs_sorted, DEFAULT_FRACTIONS, split_by=split_by, min_tests=min_tests)
    scored = (labels == str(cfg["split"])) & eligible(jobs_sorted, min_tests)
    if not scored.any():
        raise ValueError(f"{project}: no eligible jobs in split {cfg['split']!r}")

    last_build = int(jobs_sorted.loc[scored, "build_seq"].max())
    runs_filtered = runs[runs["job_id"].isin(jobs_sorted["job_id"])].sort_values(["job_id", "orig_index"])
    runs_of = dict(tuple(runs_filtered.groupby("job_id", sort=False)))
    build_of_run = runs_filtered["job_id"].map(
        dict(zip(jobs_sorted["job_id"], jobs_sorted["build_seq"], strict=True))
    )
    runs_of_build = dict(tuple(runs_filtered.groupby(build_of_run, sort=False)))
    empty_runs = runs_filtered.iloc[:0]

    rf = RecentlyFailed(float(cfg["recently_failed_alpha"]))
    orig = OriginalOrder()
    rand_rankers = [RandomOrder(s) for s in range(n_seeds)]
    p_model = FailureModel(**cfg["failure_model"])
    r_signal = TestChange()
    c_signal = TestCost()

    w_p = FusionWeights(alpha=1.0, beta=0.0, gamma=0.0, eps=default_eps)
    w_pr = weights_by_arm["p_r"]
    w_pc = weights_by_arm["p_c"]
    w_prc = weights_by_arm["p_r_c"]

    rows: list[dict[str, Any]] = []
    scored_at = scored.to_numpy()

    for build_seq, build in jobs_sorted.groupby("build_seq", sort=True):
        b_int = int(build_seq)
        if b_int > last_build:
            break
        for i in build.index[scored_at[build.index]]:
            job = jobs_sorted.loc[i].to_dict()
            j_runs = runs_of[job["job_id"]]
            tests = j_runs[["test_id", "orig_index"]].reset_index(drop=True)
            test_ids = tests["test_id"].tolist()
            failed = j_runs["failed"].to_numpy(dtype=bool)
            durations = j_runs["duration_s"].to_numpy(dtype=float)
            sha = str(job["commit_sha"])
            is_off = bool(job["is_offender"])
            jid = int(job["job_id"])

            p = np.asarray(p_model.predict(test_ids, b_int), dtype=float)
            r = r_signal.score(
                job,
                test_ids,
                diff_tokens=change_context.diff_tokens(sha) if change_context is not None else None,
                test_paths=change_context.test_paths(sha) if change_context is not None else None,
                test_token_counts=(
                    change_context.test_token_counts(sha) if change_context is not None else None
                ),
            )
            c = np.asarray(c_signal.estimate(test_ids, b_int, stat=cost_stat), dtype=float)

            orders: dict[str, np.ndarray] = {
                "original": orig.order(job, tests),
                "recently_failed": rf.order(job, tests),
                "p_only": rank_by_score(fuse_scores(p, r, c, w_p).score),
                "p_r": rank_by_score(fuse_scores(p, r, c, w_pr).score),
                "p_c": rank_by_score(fuse_scores(p, r, c, w_pc).score),
                "p_r_c": rank_by_score(fuse_scores(p, r, c, w_prc).score),
                "optimal": optimal_order(failed, durations),
            }
            rand_orders = [rr.order(job, tests) for rr in rand_rankers]

            for b_frac in budgets:
                for rname, ord_idx in orders.items():
                    rows.append(
                        {
                            "project": project,
                            "ranker": rname,
                            "job_id": jid,
                            "is_offender": is_off,
                            "budget": b_frac,
                            "recall": budget_recall(failed[ord_idx], durations[ord_idx], b_frac),
                        }
                    )
                rand_mean = float(
                    np.mean([budget_recall(failed[ro], durations[ro], b_frac) for ro in rand_orders])
                )
                rows.append(
                    {
                        "project": project,
                        "ranker": "random",
                        "job_id": jid,
                        "is_offender": is_off,
                        "budget": b_frac,
                        "recall": rand_mean,
                    }
                )

        b_runs = runs_of_build.get(b_int, empty_runs)
        rf.observe(build, b_runs)
        p_model.observe(build, b_runs)
        r_signal.observe(build, b_runs)
        c_signal.observe(b_runs, b_int)

    return pd.DataFrame(rows)


def summarize_budgets(per_job: pd.DataFrame) -> pd.DataFrame:
    """Mean recall per (subset, project, ranker, budget)."""
    parts: list[pd.DataFrame] = []
    for subset, df in (("failing", per_job), ("offenders", per_job[per_job["is_offender"].astype(bool)])):
        if df.empty:
            continue
        grp = (
            df.groupby(["project", "ranker", "budget"], sort=False)["recall"]
            .agg(jobs="size", recall="mean")
            .reset_index()
        )
        grp.insert(0, "subset", subset)
        parts.append(grp)
    return pd.concat(parts, ignore_index=True)


def check_e2_parity(summary: pd.DataFrame, e2_csv: Path, highlighted: Sequence[float]) -> pd.DataFrame:
    """Verify exact recall@10/25/50 parity against `results/e2_ablation.csv`."""
    if not e2_csv.exists():
        return pd.DataFrame()
    e2 = pd.read_csv(e2_csv)
    e2_fail = e2[e2["subset"] == "failing"]
    e4_fail = summary[summary["subset"] == "failing"]
    rows: list[dict[str, Any]] = []
    for b in highlighted:
        col = f"recall_at_{round(b * 100)}"
        e4_b = e4_fail[np.isclose(e4_fail["budget"], b)]
        merged = e4_b.merge(e2_fail[["project", "ranker", col]], on=["project", "ranker"], how="inner")
        for r in merged.itertuples(index=False):
            rows.append(
                {
                    "project": r.project,
                    "ranker": r.ranker,
                    "budget_pct": round(b * 100),
                    "diff_pp": round((float(r.recall) - float(getattr(r, col))) * 100.0, 4),
                }
            )
    return pd.DataFrame(rows)


def plot_budget_curves(summary: pd.DataFrame, projects: Sequence[str], out_png: Path) -> None:
    """Publication-ready 3-panel figure of failure recall vs. suite time budget."""
    failing = summary[summary["subset"] == "failing"]
    n_proj = len(projects)
    fig, axes = plt.subplots(1, n_proj, figsize=(4.6 * n_proj, 4.4), sharey=True, constrained_layout=True)
    if n_proj == 1:
        axes = [axes]

    highlight_x = (10.0, 25.0, 50.0)
    for ax, project in zip(axes, projects, strict=True):
        sub = failing[failing["project"] == project]
        n_jobs = int(sub["jobs"].iloc[0]) if not sub.empty else 0
        for x_guide in highlight_x:
            ax.axvline(x_guide, color="#E0E0E0", linestyle="--", linewidth=0.9, zorder=1)
        for ranker in RANKER_ORDER:
            r_df = sub[sub["ranker"] == ranker].sort_values("budget")
            if r_df.empty:
                continue
            style = PLOT_STYLES[ranker]
            x = r_df["budget"].to_numpy() * 100.0
            y = r_df["recall"].to_numpy() * 100.0
            mark_idx = [
                i
                for i, b in enumerate(r_df["budget"].to_numpy())
                if any(np.isclose(b, t) for t in (0.10, 0.25, 0.50))
            ]
            ax.plot(
                x,
                y,
                label=style["label"],
                color=style["color"],
                linestyle=style["ls"],
                linewidth=style["lw"],
                marker=style["marker"],
                markersize=5.0,
                markevery=mark_idx if style["marker"] else None,
                zorder=3 if ranker in ("p_r_c", "p_r", "optimal") else 2,
            )
        ax.set_title(f"{project} (n={n_jobs} failing jobs)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Suite Time Budget (%)", fontsize=10.5)
        ax.set_xlim(5, 100)
        ax.set_ylim(0, 104)
        ax.set_xticks([10, 25, 50, 75, 100])
        ax.grid(axis="y", color="#EFEFEF", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Failure Recall (%)", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=4,
        frameon=False,
        fontsize=9.5,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).to_numpy():
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_markdown(
    summary: pd.DataFrame,
    parity: pd.DataFrame,
    projects: Sequence[str],
    highlighted: Sequence[float],
    split_by: str,
) -> str:
    lines = [
        "# E4: Time-Budget Recall Curves",
        "",
        "Generated by `experiments/e4_budget.py` from `configs/experiments/e4.yaml`. "
        f"Split: **test** window (60/10/30 cuts in **{split_by}**); fusion weights loaded from "
        "`results/e2_tuned_weights.csv` (validation-only). Figure: `report/figures/e4_budget.png`.",
        "",
    ]
    failing = summary[summary["subset"] == "failing"]
    for project in projects:
        sub = failing[failing["project"] == project]
        piv = sub.pivot(index="ranker", columns="budget", values="recall")
        rows = []
        for ranker in RANKER_ORDER:
            if ranker not in piv.index:
                continue
            row: dict[str, Any] = {"ranker": ranker}
            for b in highlighted:
                col_match = [c for c in piv.columns if np.isclose(float(c), b)]
                val = float(piv.loc[ranker, col_match[0]]) * 100.0 if col_match else np.nan
                row[f"R@{round(b * 100)}%"] = round(val, 1)
            # Area under the budget curve (trapezoidal over evaluated points)
            xs = np.array(sorted(piv.columns), dtype=float)
            ys = np.array([float(piv.loc[ranker, x]) for x in xs], dtype=float)
            row["AUC (5-100%)"] = round(float(np.trapz(ys, xs) / (xs[-1] - xs[0])) * 100.0, 1)
            rows.append(row)
        lines += [f"## {project} — Failure Recall (%) by Time Budget", "", _md_table(pd.DataFrame(rows)), ""]

    if not parity.empty:
        max_diff = float(parity["diff_pp"].abs().max())
        lines += [
            "## Parity Check vs E2 (`recall_at_10/25/50`)",
            "",
            "Max absolute difference across all shared (project, ranker, budget) cells: "
            f"**{max_diff:.4f} pp**.",
            "",
        ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/e4.yaml")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/rtptorrent")
    ap.add_argument("--interim", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e4_budget.md")
    ap.add_argument("--figure", type=Path, default=ROOT / "report/figures/e4_budget.png")
    ap.add_argument("--e2-csv", type=Path, default=ROOT / "results/e2_ablation.csv")
    ap.add_argument("--split-by", choices=["builds", "eligible"])
    ap.add_argument("--projects", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    split_by = args.split_by or cfg["split_by"]
    projects = args.projects or cfg["projects"]
    weights_map = load_tuned_weights(ROOT / cfg["tuned_weights_csv"], float(cfg["default_eps"]))

    per_job_parts: list[pd.DataFrame] = []
    for p in projects:
        t0 = time.time()
        jobs = pd.read_parquet(args.processed / p / "jobs.parquet")
        runs = pd.read_parquet(args.processed / p / "test_runs.parquet")
        ctx = load_change_context(repo_path(args.raw, p), jobs, runs, args.interim, p)
        arm_weights = {arm: weights_map[(p, arm)] for arm in ("p_r", "p_c", "p_r_c")}
        pj = compute_project_budget_curves(p, jobs, runs, ctx, arm_weights, cfg, split_by)
        per_job_parts.append(pj)
        print(f"{p}: {pj['job_id'].nunique()} jobs x {len(cfg['budgets'])} budgets [{time.time() - t0:.1f}s]")

    per_job = pd.concat(per_job_parts, ignore_index=True)
    summary = summarize_budgets(per_job)
    highlighted = [float(b) for b in cfg["highlighted_budgets"]]
    parity = check_e2_parity(summary, args.e2_csv, highlighted)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary.assign(split_by=split_by).to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.4f")
    args.out.write_text(render_markdown(summary, parity, projects, highlighted, split_by))
    plot_budget_curves(summary, projects, args.figure)
    print(f"wrote {args.out}, {args.out.with_suffix('.csv').name}, and {args.figure}")


if __name__ == "__main__":
    main()
