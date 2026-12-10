"""Smoke tests for E4 budget curves and E6 cross-project aggregation."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e4_budget import (  # noqa: E402
    compute_project_budget_curves,
    plot_budget_curves,
    render_markdown,
    summarize_budgets,
)
from experiments.e6_projects import build_e6_table, cross_project_summary  # noqa: E402

from synthetic import job, make_project  # noqa: E402
from tcp.core.fusion.engine import FusionWeights  # noqa: E402


def test_e4_budget_curves_monotone_and_plot_created(tmp_path):
    builds = [
        [job(True, True, False, False, False, False, durations=[10.0, 1.0, 2.0, 2.0, 2.0, 2.0])]
        for _ in range(12)
    ]
    jobs, runs = make_project(builds, offenders=(1121,))
    jobs["changed_files"] = [["src/Mod.java", "T1"] for _ in range(len(jobs))]

    cfg = yaml.safe_load((ROOT / "configs/experiments/e4.yaml").read_text())
    cfg = {
        **cfg,
        "random_seeds": 2,
        "failure_model": {"retrain_every": 2, "min_failures": 4},
        "budgets": [0.10, 0.25, 0.50, 1.00],
    }
    weights = {
        "p_r": FusionWeights(1.0, 0.5, 0.0, 1e-3),
        "p_c": FusionWeights(1.0, 0.0, 0.5, 1e-3),
        "p_r_c": FusionWeights(1.0, 0.5, 0.5, 1e-3),
    }
    pj = compute_project_budget_curves("demo", jobs, runs, None, weights, cfg, "eligible")
    summary = summarize_budgets(pj)
    failing = summary[summary["subset"] == "failing"]
    for _, grp in failing.groupby("ranker"):
        recalls = grp.sort_values("budget")["recall"].to_numpy()
        assert np.all(np.diff(recalls) >= -1e-12)
        assert np.isclose(recalls[-1], 1.0)

    fig_path = tmp_path / "e4.png"
    plot_budget_curves(summary, ["demo"], fig_path)
    assert fig_path.is_file() and fig_path.stat().st_size > 1000
    md = render_markdown(summary, pd.DataFrame(), ["demo"], [0.10, 0.25, 0.50], "eligible")
    assert "AUC (5-100%)" in md


def test_e6_combines_e1_and_e2_without_duplicates():
    e1 = pd.DataFrame(
        {
            "ranker": ["original", "p_only"],
            "job_id": [1, 1],
            "build_seq": [0, 0],
            "split": ["test", "test"],
            "is_offender": [True, True],
            "n_tests": [10, 10],
            "n_failed": [1, 1],
            "apfd": [0.5, 0.8],
            "apfdc": [0.5, 0.8],
            "ttff_s": [5.0, 2.0],
            "recall_at_10": [0.0, 0.5],
            "recall_at_25": [0.0, 1.0],
            "recall_at_50": [0.5, 1.0],
            "project": ["projA", "projA"],
            "split_by": ["eligible", "eligible"],
        }
    )
    e2 = pd.DataFrame(
        {
            "ranker": ["p_only", "p_r_c"],
            "job_id": [1, 1],
            "build_seq": [0, 0],
            "split": ["test", "test"],
            "is_offender": [True, True],
            "n_tests": [10, 10],
            "n_failed": [1, 1],
            "apfd": [0.81, 0.9],
            "apfdc": [0.81, 0.92],
            "ttff_s": [2.0, 1.0],
            "recall_at_10": [0.5, 1.0],
            "recall_at_25": [1.0, 1.0],
            "recall_at_50": [1.0, 1.0],
            "latency_ms": [0.2, 1.0],
            "project": ["projA", "projA"],
            "split_by": ["eligible", "eligible"],
        }
    )
    tbl = build_e6_table(e1, e2, ["projA"], ["original", "p_only", "p_r_c"])
    failing = tbl[tbl["subset"] == "failing"]
    assert failing["ranker"].tolist() == ["original", "p_only", "p_r_c"]
    # Prefers E2's p_only over E1's
    assert np.isclose(failing.loc[failing["ranker"] == "p_only", "apfd"].iloc[0], 0.81)
    macro = cross_project_summary(tbl, ["projA"])
    assert len(macro) == 3
