"""End-to-end smoke test for E2 ablation helpers on a synthetic project."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e2_ablation import (  # noqa: E402
    build_comparisons,
    render_markdown,
    run_project,
    summarize_with_latency,
)

from synthetic import job, make_project  # noqa: E402


def test_e2_run_project_synthetic_produces_all_arms_and_stats():
    builds = [
        [job(True, True, False, False, False, False, durations=[20.0, 0.5, 2.0, 2.0, 2.0, 2.0])]
        for _ in range(12)
    ]
    jobs, runs = make_project(builds, offenders=(1000, 1121))
    jobs["changed_files"] = [["src/Mod.java", "T1"] for _ in range(len(jobs))]

    cfg = yaml.safe_load((ROOT / "configs/experiments/e2.yaml").read_text())
    cfg = {
        **cfg,
        "failure_model": {"retrain_every": 2, "min_failures": 4},
        "tuning": {
            "metric": "apfdc",
            "weight_grid": [0.05, 0.5, 2.0],
            "eps_grid": [0.001],
            "default_eps": 0.001,
        },
    }
    per_job, tuned = run_project(
        "demo",
        jobs,
        runs,
        change_context=None,
        cfg=cfg,
        naming_patterns=[r"^(?P<src>.+)Test$"],
        split_by="eligible",
    )
    assert set(tuned["ranker"]) == {
        "p_r",
        "p_c",
        "p_r_c",
        "p_r_co_change",
        "p_r_bm25",
        "p_r_co_failure",
        "p_r_path",
        "p_r_naming",
    }
    summary = summarize_with_latency(per_job)
    assert "mean_latency_ms" in summary.columns
    assert "p95_latency_ms" in summary.columns
    assert np.isfinite(
        summary.loc[
            (summary["subset"] == "failing") & (summary["ranker"] == "p_r_c"),
            "mean_latency_ms",
        ].iloc[0]
    )
    comps = build_comparisons(per_job, ["demo"])
    assert not comps.empty
    md = render_markdown(summary, tuned, comps, per_job.iloc[:0], ["demo"], "eligible")
    assert "Gate 3 Summary" in md
