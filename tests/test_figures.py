"""Deterministic generation tests for Phase 5 publication figures."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.make_figures import E2_RANKERS, plot_e2_ablation, plot_e7_cost  # noqa: E402


def test_plot_e2_ablation_and_e7_cost_from_csv(tmp_path):
    projects = ("projA", "projB")

    e2_rows = []
    for p_idx, proj in enumerate(projects):
        for r_idx, (rkey, _, _, _) in enumerate(E2_RANKERS):
            e2_rows.append(
                {
                    "project": proj,
                    "ranker": rkey,
                    "subset": "failing",
                    "jobs": 50 + 10 * p_idx,
                    "apfd": 0.85 + 0.01 * r_idx,
                    "apfdc": 0.82 + 0.01 * r_idx,
                    "ttff_s": 25.0 - 1.5 * r_idx + 10.0 * p_idx,
                }
            )
    e2_csv = tmp_path / "e2.csv"
    pd.DataFrame(e2_rows).to_csv(e2_csv, index=False)

    e7_rows = []
    for p_idx, proj in enumerate(projects):
        scale = 1.0 + 9.0 * p_idx
        for r_idx, rkey in enumerate(("p_only", "p_r_c")):
            e7_rows.append(
                {
                    "project": proj,
                    "subset": "failing",
                    "ranker": rkey,
                    "net_orig_minutes": (100.0 + 10.0 * r_idx) * scale,
                    "gross_rf_minutes": (5.0 + 2.0 * r_idx) * scale,
                    "overhead_minutes": 0.5,
                    "net_orig_usd_low": (0.8 + 0.1 * r_idx) * scale,
                    "net_orig_usd_mid": (1.6 + 0.2 * r_idx) * scale,
                    "net_orig_usd_high": (3.2 + 0.4 * r_idx) * scale,
                    "net_orig_kg_co2_low": (0.005 + 0.001 * r_idx) * scale,
                    "net_orig_kg_co2_mid": (0.03 + 0.005 * r_idx) * scale,
                    "net_orig_kg_co2_high": (0.08 + 0.01 * r_idx) * scale,
                }
            )
    e7_csv = tmp_path / "e7.csv"
    pd.DataFrame(e7_rows).to_csv(e7_csv, index=False)

    e2_png = tmp_path / "e2.png"
    e7_png = tmp_path / "e7.png"
    plot_e2_ablation(e2_csv, e2_png, projects=projects)
    plot_e7_cost(e7_csv, e7_png, projects=projects)

    assert e2_png.is_file() and e2_png.stat().st_size > 1000
    assert e7_png.is_file() and e7_png.stat().st_size > 1000
    # PNG magic header check
    assert e2_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert e7_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
