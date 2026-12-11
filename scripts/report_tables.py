"""Report-only tables (Phase 5): Holm-adjusted E2 p-values and naming-rule firing rates.

The thesis report (Chapters 5-7) quotes two sets of numbers that no Gate 4 experiment writes. This
script computes both, so every reported number still comes from a script (AGENTS.md):

  holm    Holm-Bonferroni adjusted p-values for the headline E2 family: every comparison of p_r, p_c
          and p_r_c against p_only and recently_failed on APFD, APFDc and TTFF for the three main
          projects, failing jobs: 3 x 2 x 3 x 3 = 54 paired Wilcoxon tests from
          results/e2_ablation_stats.csv. `better_jobs` / `worse_jobs` flip the CSV's wins / losses for
          TTFF, where a positive difference (a "win" in the CSV) means a slower first failure.
  naming  How often the optional Java naming rules (configs/naming/java.yaml) fire on each project's
          test split (eligible jobs, the E2 cut rule): runs with name_match = 1, overall and among
          failing runs. The rule is evaluated by the same TestChange name_match component E2 uses,
          on test IDs (class names), which equal the test-file stem for top-level test classes.

Reads results/e2_ablation_stats.csv, configs/ and data/processed/; writes only
results/e2_holm_and_naming.csv and refuses to overwrite a Gate 4 output.

Usage:
  python scripts/report_tables.py
  python scripts/report_tables.py --no-naming     # Holm only, no data/processed needed
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.eval.harness import assign_splits, eligible  # noqa: E402
from tcp.core.signals.change import NAME_MATCH_FEATURE, TestChange  # noqa: E402

MAIN_PROJECTS: tuple[str, ...] = ("okhttp", "cloudify", "titan")
FUSION_ARMS: tuple[str, ...] = ("p_r", "p_c", "p_r_c")
BASELINES: tuple[str, ...] = ("p_only", "recently_failed")
METRICS: tuple[str, ...] = ("apfd", "apfdc", "ttff_s")
LOWER_IS_BETTER: frozenset[str] = frozenset({"ttff_s"})
ALPHA = 0.05

# Files written by E1-E7 and the Phase 1 scripts at the Gate 4 freeze; never overwritten from here.
GATE4_OUTPUTS: frozenset[str] = frozenset(
    {
        "e1_baselines.csv",
        "e2_ablation.csv",
        "e2_ablation_stats.csv",
        "e2_tuned_weights.csv",
        "e4_budget.csv",
        "e6_projects.csv",
        "e6_macro_summary.csv",
        "e7_cost.csv",
        "phase1_join_report.csv",
        "phase1_survey.csv",
    }
)


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values, in input order (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1:
        raise ValueError("need a 1-D sequence of p-values")
    if p.size == 0:
        return p.copy()
    if not np.all((p >= 0.0) & (p <= 1.0)):
        raise ValueError("p-values must lie in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="mergesort")
    stepped = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m, dtype=float)
    out[order] = np.minimum(stepped, 1.0)
    return out


def headline_family(
    stats: pd.DataFrame,
    *,
    projects: Sequence[str] = MAIN_PROJECTS,
    arms: Sequence[str] = FUSION_ARMS,
    baselines: Sequence[str] = BASELINES,
    metrics: Sequence[str] = METRICS,
    subset: str = "failing",
) -> pd.DataFrame:
    """The headline E2 comparisons with Holm-adjusted p-values, most significant first."""
    fam = stats[
        (stats["subset"] == subset)
        & stats["project"].isin(projects)
        & stats["ranker"].isin(arms)
        & stats["baseline"].isin(baselines)
        & stats["metric"].isin(metrics)
    ].copy()
    expected = len(projects) * len(arms) * len(baselines) * len(metrics)
    if len(fam) != expected:
        raise ValueError(f"expected {expected} comparisons in the family, found {len(fam)}")
    fam["p_holm"] = holm_adjust(fam["p"].to_numpy(dtype=float))
    fam["significant_holm"] = fam["p_holm"] < ALPHA
    lower = fam["metric"].isin(LOWER_IS_BETTER).to_numpy()
    fam["better_jobs"] = np.where(lower, fam["losses"], fam["wins"])
    fam["worse_jobs"] = np.where(lower, fam["wins"], fam["losses"])
    cols = [
        "project",
        "metric",
        "ranker",
        "baseline",
        "jobs",
        "mean_diff",
        "better_jobs",
        "worse_jobs",
        "p",
        "p_holm",
        "significant_holm",
    ]
    fam = fam.sort_values(["p", "project", "metric", "ranker", "baseline"], kind="mergesort")
    return fam[cols].reset_index(drop=True)


def load_naming_patterns(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text()) or {}
    return [str(p) for p in data.get("test_patterns", [])]


def naming_coverage(jobs: pd.DataFrame, runs: pd.DataFrame, patterns: Sequence[str]) -> dict[str, float]:
    """How often name_match fires on the runs of `jobs`: all runs and failing runs.

    `jobs` needs job_id, build_seq and changed_files; `runs` needs job_id, test_id and failed.
    """
    signal = TestChange(components=(NAME_MATCH_FEATURE,), use_naming_rules=True, naming_patterns=patterns)
    col = signal.feature_names.index(NAME_MATCH_FEATURE)
    runs_of = {int(jid): grp for jid, grp in runs.groupby("job_id", sort=False)}
    n_runs = n_fired = n_failing = n_fired_failing = 0
    for job in jobs.to_dict("records"):
        j_runs = runs_of.get(int(job["job_id"]))
        if j_runs is None or j_runs.empty:
            continue
        fired = signal.features(job, j_runs["test_id"].tolist())[:, col] > 0.0
        failed = j_runs["failed"].to_numpy(dtype=bool)
        n_runs += fired.size
        n_fired += int(fired.sum())
        n_failing += int(failed.sum())
        n_fired_failing += int((fired & failed).sum())
    return {
        "runs": n_runs,
        "fired": n_fired,
        "fire_rate": n_fired / n_runs if n_runs else float("nan"),
        "failing_runs": n_failing,
        "fired_failing": n_fired_failing,
    }


def eligible_test_jobs(jobs: pd.DataFrame, *, split_by: str, min_tests: int) -> pd.DataFrame:
    """Eligible jobs of the test split, cut exactly as the experiments cut it."""
    ordered = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(ordered, split_by=split_by, min_tests=min_tests)
    return ordered[(labels == "test") & eligible(ordered, min_tests)]


def _fmt(df: pd.DataFrame) -> str:
    return df.to_string(index=False, float_format=lambda x: f"{x:.3g}")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", type=Path, default=ROOT / "results/e2_ablation_stats.csv")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/e2.yaml")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e2_holm_and_naming.csv")
    ap.add_argument("--no-naming", action="store_true", help="skip the naming firing rates")
    args = ap.parse_args(argv)
    if args.out.name in GATE4_OUTPUTS:
        raise ValueError(f"refusing to overwrite the Gate 4 output {args.out.name}")

    holm = headline_family(pd.read_csv(args.stats))
    print(
        f"Holm family: m = {len(holm)}, raw p < {ALPHA}: {int((holm['p'] < ALPHA).sum())}, "
        f"Holm p < {ALPHA}: {int(holm['significant_holm'].sum())}"
    )
    print(_fmt(holm[holm["p"] < ALPHA]))
    parts = [holm.assign(section="holm")]

    if not args.no_naming:
        cfg = yaml.safe_load(args.config.read_text())
        patterns = load_naming_patterns(ROOT / cfg["naming_config"])
        rows = []
        for project in cfg["projects"]:
            jobs = pd.read_parquet(args.processed / project / "jobs.parquet")
            runs = pd.read_parquet(args.processed / project / "test_runs.parquet")
            split_by, min_tests = str(cfg["split_by"]), int(cfg["min_tests"])
            test_jobs = eligible_test_jobs(jobs, split_by=split_by, min_tests=min_tests)
            test_runs = runs[runs["job_id"].isin(test_jobs["job_id"])]
            rows.append({"project": project, **naming_coverage(test_jobs, test_runs, patterns)})
        naming = pd.DataFrame(rows)
        print("\nNaming-rule firing on the test split (configs/naming/java.yaml):")
        print(_fmt(naming))
        parts.append(naming.assign(section="naming"))

    out = pd.concat(parts, ignore_index=True)
    out = out[["section", *[c for c in out.columns if c != "section"]]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, float_format="%.6g")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
