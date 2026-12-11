"""scripts/report_tables.py: Holm adjustment, the E2 headline family, and naming-rule firing rates."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.report_tables import (  # noqa: E402
    BASELINES,
    FUSION_ARMS,
    MAIN_PROJECTS,
    METRICS,
    headline_family,
    holm_adjust,
    load_naming_patterns,
    main,
    naming_coverage,
)

STATS_CSV = ROOT / "results/e2_ablation_stats.csv"


def _row(project, metric, ranker, baseline, p, *, wins=3, losses=1, subset="failing"):
    return {
        "subset": subset,
        "project": project,
        "metric": metric,
        "ranker": ranker,
        "baseline": baseline,
        "jobs": 10,
        "mean_a": 0.6,
        "mean_b": 0.5,
        "mean_diff": 0.1,
        "wins": wins,
        "losses": losses,
        "p": p,
        "a12": 0.5,
        "magnitude": "negligible",
    }


def _family_rows(p=0.5):
    return [
        _row(pr, m, r, b, p) for pr in MAIN_PROJECTS for m in METRICS for r in FUSION_ARMS for b in BASELINES
    ]


def test_holm_adjust_matches_a_hand_worked_example():
    # sorted p: 0.005, 0.01, 0.03, 0.04; times 4, 3, 2, 1 -> 0.02, 0.03, 0.06, 0.04; running max -> 0.06
    np.testing.assert_allclose(holm_adjust([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_holm_adjust_caps_at_one_and_checks_input():
    np.testing.assert_allclose(holm_adjust([0.5, 0.9]), [1.0, 1.0])
    assert holm_adjust([]).size == 0
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        holm_adjust([1.5])
    with pytest.raises(ValueError, match="1-D"):
        holm_adjust([[0.1, 0.2]])


def test_headline_family_keeps_the_54_tests_and_flips_ttff_wins():
    rows = _family_rows()
    rows[0]["p"] = 1e-6
    rows += [
        _row("HikariCP", "apfd", "p_r", "p_only", 1e-9),  # dev project: outside the family
        _row("okhttp", "apfd", "p_r", "p_only", 1e-9, subset="offenders"),
        _row("okhttp", "apfd", "p_r_bm25", "p_only", 1e-9),  # R sub-ablation: outside the family
    ]
    fam = headline_family(pd.DataFrame(rows))
    assert len(fam) == 54
    assert fam.loc[0, "p_holm"] == pytest.approx(54e-6)
    assert int(fam["significant_holm"].sum()) == 1
    ttff = fam[fam["metric"] == "ttff_s"].iloc[0]
    assert (ttff["better_jobs"], ttff["worse_jobs"]) == (1, 3)  # a TTFF "win" in the CSV is a slower job
    apfd = fam[fam["metric"] == "apfd"].iloc[0]
    assert (apfd["better_jobs"], apfd["worse_jobs"]) == (3, 1)


def test_headline_family_rejects_an_incomplete_family():
    with pytest.raises(ValueError, match="expected 54"):
        headline_family(pd.DataFrame(_family_rows()[:-1]))


@pytest.mark.skipif(not STATS_CSV.exists(), reason="E2 results not present")
def test_committed_e2_results_match_the_report():
    """Chapter 5 quotes these counts; if E2 is ever re-run, this flags report drift."""
    fam = headline_family(pd.read_csv(STATS_CSV))
    assert len(fam) == 54
    assert int((fam["p"] < 0.05).sum()) == 14
    sig = fam[fam["significant_holm"]]
    assert len(sig) == 5
    gains = sig[sig["mean_diff"] > 0]
    assert set(zip(gains["project"], gains["metric"], gains["ranker"], strict=True)) == {
        ("cloudify", "apfd", "p_r"),
        ("cloudify", "apfd", "p_r_c"),
    }
    assert set(sig.loc[sig["mean_diff"] < 0, "project"]) == {"okhttp"}


def test_naming_coverage_counts_fires_on_all_and_failing_runs():
    patterns = load_naming_patterns(ROOT / "configs/naming/java.yaml")
    jobs = pd.DataFrame(
        {
            "job_id": [1, 2],
            "build_seq": [0, 1],
            "changed_files": [
                ["src/main/java/com/a/Foo.java"],
                ["src/main/java/com/a/Baz.java", "README.md"],
            ],
        }
    )
    runs = pd.DataFrame(
        {
            "job_id": [1, 1, 1, 2, 2],
            "test_id": ["com.a.FooTest", "com.a.BarTest", "com.a.TestBaz", "com.a.TestBaz", "com.a.FooTest"],
            "failed": [True, True, False, True, False],
        }
    )
    out = naming_coverage(jobs, runs, patterns)
    # job 1: FooTest fires (Foo changed); job 2: TestBaz fires (Baz changed); the rest do not
    assert (out["runs"], out["fired"]) == (5, 2)
    assert (out["failing_runs"], out["fired_failing"]) == (3, 2)
    assert out["fire_rate"] == pytest.approx(0.4)


def test_main_writes_its_own_csv(tmp_path):
    stats = tmp_path / "stats.csv"
    pd.DataFrame(_family_rows(0.2)).to_csv(stats, index=False)
    out = tmp_path / "holm.csv"
    assert main(["--stats", str(stats), "--out", str(out), "--no-naming"]) == 0
    table = pd.read_csv(out)
    assert len(table) == 54
    assert (table["section"] == "holm").all()


def test_main_refuses_to_overwrite_a_gate4_output(tmp_path):
    with pytest.raises(ValueError, match="Gate 4"):
        main(["--out", str(tmp_path / "e2_ablation_stats.csv"), "--no-naming"])
