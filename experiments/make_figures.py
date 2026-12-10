"""Phase 5: generate publication-ready figures from results CSVs into `report/figures/`.

Reads `results/e2_ablation.csv` and `results/e7_cost.csv` (deterministic, no model reruns) and writes:
  - `report/figures/e2_ablation.png`
  - `report/figures/e7_cost.png`

Usage:
  python experiments/make_figures.py
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROJECTS: tuple[str, ...] = ("okhttp", "cloudify", "titan")

# Colorblind-safe Okabe-Ito palette
E2_RANKERS: tuple[tuple[str, str, str, str], ...] = (
    ("recently_failed", "Recently failed", "#E69F00", ""),
    ("p_only", "P only", "#CC79A7", ""),
    ("p_r", "P + R (lang-neutral)", "#0072B2", ""),
    ("p_r_naming", "P + R (Java naming)", "#56B4E9", "//"),
    ("p_c", "P + C", "#009E73", ""),
    ("p_r_c", "P + R + C", "#D55E00", ""),
)

SCENARIO_STYLES: tuple[tuple[str, str, str], ...] = (
    ("low", "Low", "#56B4E9"),
    ("mid", "Mid", "#0072B2"),
    ("high", "High", "#D55E00"),
)


def plot_e2_ablation(
    e2_csv: Path,
    out_png: Path,
    *,
    projects: Sequence[str] = DEFAULT_PROJECTS,
) -> None:
    """Plot APFDc (%) and TTFF (s) across main ablation arms + Java naming parity check."""
    df = pd.read_csv(e2_csv)
    failing = df[df["subset"] == "failing"]

    n_proj = len(projects)
    fig, axes = plt.subplots(
        2,
        n_proj,
        figsize=(4.7 * n_proj, 6.8),
        constrained_layout=True,
    )
    if n_proj == 1:
        axes = np.asarray(axes).reshape(2, 1)

    x = np.arange(len(E2_RANKERS), dtype=float)
    bar_w = 0.72

    for col_idx, project in enumerate(projects):
        sub = failing[failing["project"] == project].set_index("ranker")
        n_jobs = int(sub["jobs"].iloc[0]) if not sub.empty else 0

        # Top row: APFDc (%)
        ax_top = axes[0, col_idx]
        apfdc_vals = [float(sub.loc[r, "apfdc"]) * 100.0 for r, _, _, _ in E2_RANKERS]
        for i, (rkey, label, color, hatch) in enumerate(E2_RANKERS):
            bar = ax_top.bar(
                x[i],
                apfdc_vals[i],
                width=bar_w,
                color=color,
                edgecolor="#222222",
                linewidth=0.6,
                hatch=hatch,
                label=label if col_idx == 0 else None,
                zorder=3,
            )
            ax_top.text(
                bar[0].get_x() + bar[0].get_width() / 2.0,
                apfdc_vals[i] + 0.6,
                f"{apfdc_vals[i]:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if rkey in ("p_r", "p_r_c") else "normal",
            )

        y_min = max(0.0, min(apfdc_vals) - 6.0)
        y_max = min(100.0, max(apfdc_vals) + 4.5)
        ax_top.set_ylim(y_min, y_max)
        ax_top.set_title(f"{project} (n={n_jobs} failing jobs)", fontsize=11.5, fontweight="bold")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([])
        ax_top.grid(axis="y", color="#EAEAEA", linewidth=0.8, zorder=1)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)

        # Bottom row: TTFF (s)
        ax_bot = axes[1, col_idx]
        ttff_vals = [float(sub.loc[r, "ttff_s"]) for r, _, _, _ in E2_RANKERS]
        for i, (rkey, _, color, hatch) in enumerate(E2_RANKERS):
            bar = ax_bot.bar(
                x[i],
                ttff_vals[i],
                width=bar_w,
                color=color,
                edgecolor="#222222",
                linewidth=0.6,
                hatch=hatch,
                zorder=3,
            )
            fmt = f"{ttff_vals[i]:.0f}" if ttff_vals[i] >= 100.0 else f"{ttff_vals[i]:.1f}"
            ax_bot.text(
                bar[0].get_x() + bar[0].get_width() / 2.0,
                ttff_vals[i] + max(ttff_vals) * 0.02,
                fmt,
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if rkey in ("p_r", "p_r_c") else "normal",
            )

        ax_bot.set_ylim(0.0, max(ttff_vals) * 1.18)
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels(
            ["RF", "P", "P+R", "P+R\n(Java)", "P+C", "P+R+C"],
            fontsize=8.8,
        )
        ax_bot.grid(axis="y", color="#EAEAEA", linewidth=0.8, zorder=1)
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("APFDc (%)\n(higher is better)", fontsize=10.5)
    axes[1, 0].set_ylabel("Mean TTFF (s)\n(lower is better)", fontsize=10.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=6,
        frameon=False,
        fontsize=9.0,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_e7_cost(
    e7_csv: Path,
    out_png: Path,
    *,
    projects: Sequence[str] = DEFAULT_PROJECTS,
) -> None:
    """Plot net runner-minutes saved and low/mid/high USD & kg CO2e sensitivity."""
    df = pd.read_csv(e7_csv)
    failing = df[df["subset"] == "failing"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), constrained_layout=True)
    x = np.arange(len(projects), dtype=float)

    # Panel A: Net runner-minutes saved (p_only vs p_r_c over original and over recently_failed)
    ax_min = axes[0]
    w_a = 0.20
    minute_series = [
        ("P only vs. Original", "p_only", "net_orig", "#CC79A7", ""),
        ("P+R+C vs. Original", "p_r_c", "net_orig", "#D55E00", ""),
        ("P only vs. RF", "p_only", "net_rf", "#56B4E9", "//"),
        ("P+R+C vs. RF", "p_r_c", "net_rf", "#0072B2", "//"),
    ]
    for idx, (label, rkey, metric_kind, color, hatch) in enumerate(minute_series):
        vals = []
        for p in projects:
            row = failing[(failing["project"] == p) & (failing["ranker"] == rkey)].iloc[0]
            if metric_kind == "net_orig":
                vals.append(max(0.01, float(row["net_orig_minutes"])))
            else:
                vals.append(max(0.01, float(row["gross_rf_minutes"]) - float(row["overhead_minutes"])))
        offset = (idx - 1.5) * w_a
        bars = ax_min.bar(
            x + offset,
            vals,
            width=w_a,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            hatch=hatch,
            label=label,
            zorder=3,
        )
        for bar, v in zip(bars, vals, strict=True):
            lbl = f"{v:.0f}" if v >= 100.0 else f"{v:.1f}"
            ax_min.text(
                bar.get_x() + bar.get_width() / 2.0,
                v * 1.15,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=0,
            )

    ax_min.set_yscale("log")
    ax_min.set_ylim(1.0, 9000.0)
    ax_min.set_xticks(x)
    ax_min.set_xticklabels(projects, fontsize=10.0, fontweight="bold")
    ax_min.set_ylabel("Net Runner-Minutes Saved (log scale)", fontsize=10.0)
    ax_min.set_title("Net Time Saved (After Overhead)", fontsize=11.0, fontweight="bold")
    ax_min.grid(axis="y", which="major", color="#EAEAEA", linewidth=0.8, zorder=1)
    ax_min.spines["top"].set_visible(False)
    ax_min.spines["right"].set_visible(False)
    ax_min.legend(loc="upper left", frameon=False, fontsize=8.0)

    # Panel B & Panel C: Low / Mid / High USD and kg CO2e for p_r_c
    w_s = 0.24
    prc = failing[failing["ranker"] == "p_r_c"].set_index("project")

    for ax, prefix, title, ylabel, fmt in (
        (axes[1], "net_orig_usd", "P+R+C Net Runner Spend Saved", "Net USD Saved (log scale)", "${:.2f}"),
        (
            axes[2],
            "net_orig_kg_co2",
            "P+R+C Net Carbon Saved",
            "Net kg CO2e Saved (log scale)",
            "{:.3f}",
        ),
    ):
        all_vals: list[float] = []
        for idx, (scen, label, color) in enumerate(SCENARIO_STYLES):
            vals = [max(1e-5, float(prc.loc[p, f"{prefix}_{scen}"])) for p in projects]
            all_vals.extend(vals)
            offset = (idx - 1.0) * w_s
            bars = ax.bar(
                x + offset,
                vals,
                width=w_s,
                color=color,
                edgecolor="#222222",
                linewidth=0.6,
                label=label,
                zorder=3,
            )
            for bar, v in zip(bars, vals, strict=True):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v * 1.15,
                    fmt.format(v),
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                )
        ax.set_yscale("log")
        ax.set_ylim(min(all_vals) * 0.45, max(all_vals) * 3.0)
        ax.set_xticks(x)
        ax.set_xticklabels(projects, fontsize=10.0, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.0)
        ax.set_title(title, fontsize=11.0, fontweight="bold")
        ax.grid(axis="y", which="major", color="#EAEAEA", linewidth=0.8, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=False, fontsize=8.5, title="Rate scenario", title_fontsize=8.5)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--figures", type=Path, default=ROOT / "report/figures")
    args = ap.parse_args()

    plot_e2_ablation(args.results / "e2_ablation.csv", args.figures / "e2_ablation.png")
    plot_e7_cost(args.results / "e7_cost.csv", args.figures / "e7_cost.png")
    print(f"wrote {args.figures / 'e2_ablation.png'} and {args.figures / 'e7_cost.png'}")


if __name__ == "__main__":
    main()
