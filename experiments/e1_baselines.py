"""E1 (Phase 2): baselines and the P-only failure model on the test window -> results/e1_baselines.{md,csv}.

Rankers: CI order, random (mean of N seeds), shortest-first, recently-failed, the orders RTPTorrent
publishes (recently-failed, matrix-naive, matrix-conditional-prob), P-only (XGBoost on the history
features) and the optimal ceiling. Also writes the Gate 2 check (P-only against random and against
recently-failed: Wilcoxon signed-rank and A12 on APFD), a sanity check of the harness against the
published orders and the MSR 2020 paper, and the per-job rows to data/interim/e1_per_job.parquet.

Usage:
  python experiments/e1_baselines.py                        # settings from configs/experiments/e1.yaml
  python experiments/e1_baselines.py --split-by eligible    # count the 60/10/30 cuts in failing jobs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.eval.baselines import (  # noqa: E402
    FixedOrder,
    OriginalOrder,
    RandomOrder,
    RecentlyFailed,
    ShortestFirst,
)
from tcp.core.eval.harness import RESULT_ID_COLUMNS, replay, replay_optimal, summarize  # noqa: E402
from tcp.core.eval.stats import compare  # noqa: E402
from tcp.core.models.failure_model import FailureModel  # noqa: E402
from tcp.ingest.rtptorrent import project_folder, read_published_orders  # noqa: E402

SHOWN = {"apfd": "APFD %", "apfdc": "APFDc %", "ttff_s": "TTFF s", "recall_at_25": "found in 25% time %"}


def mean_over_seeds(per_job: pd.DataFrame) -> pd.DataFrame:
    ids = list(RESULT_ID_COLUMNS)
    return per_job.groupby(ids, sort=False).mean(numeric_only=True).reset_index()


def run_project(jobs, runs, folder, cfg, split_by) -> pd.DataFrame:
    kw = {"split": cfg["split"], "split_by": split_by, "min_tests": cfg["min_tests"]}
    parts = [
        replay(OriginalOrder(), jobs, runs, **kw),
        mean_over_seeds(
            pd.concat([replay(RandomOrder(s), jobs, runs, **kw) for s in range(cfg["random_seeds"])])
        ),
        replay(ShortestFirst(), jobs, runs, **kw),
        replay(RecentlyFailed(cfg["recently_failed_alpha"]), jobs, runs, **kw),
    ]
    for strategy in cfg["published"]:
        ranker = FixedOrder(f"published {strategy}", read_published_orders(folder, strategy))
        parts.append(replay(ranker, jobs, runs, **kw))
    parts.append(replay(FailureModel(**cfg["failure_model"]), jobs, runs, **kw))
    parts.append(replay_optimal(jobs, runs, **kw))
    return pd.concat(parts, ignore_index=True)


def gate2(per_job: pd.DataFrame, projects: list[str]) -> pd.DataFrame:
    """P-only against random and against recently-failed, on the APFD of the same jobs."""
    rows = []
    for p in projects:
        apfd = per_job[per_job["project"] == p].pivot(index="job_id", columns="ranker", values="apfd")
        vs_random = compare(apfd["p_only"], apfd["random"])
        vs_rf = compare(apfd["p_only"], apfd["recently_failed"])
        rows.append(
            {
                "project": p,
                "jobs": vs_random["jobs"],
                "P-only APFD %": round(100 * vs_random["mean_a"], 1),
                "random APFD %": round(100 * vs_random["mean_b"], 1),
                "p vs random": f"{vs_random['p']:.1e}",
                "A12 vs random": f"{vs_random['a12']:.2f} ({vs_random['magnitude']})",
                "recently-failed APFD %": round(100 * vs_rf["mean_b"], 1),
                "wins / losses vs recently-failed": f"{vs_rf['wins']} / {vs_rf['losses']}",
                "p vs recently-failed": f"{vs_rf['p']:.2g}",
                "A12 vs recently-failed": f"{vs_rf['a12']:.2f} ({vs_rf['magnitude']})",
                "Gate 2": "pass" if vs_random["mean_diff"] > 0 and vs_random["p"] < 0.05 else "FAIL",
            }
        )
    return pd.DataFrame(rows)


def same(a: pd.Series, b: pd.Series) -> float:
    """Share of jobs on which two rankers get the same APFD (aligned on job id)."""
    return float(((a - b.reindex(a.index)).abs() < 1e-12).mean())


def sanity(project, jobs, runs, folder, cfg) -> dict:
    """On all failing jobs: does our harness score the published orders as the paper reports, and does
    our recently-failed ranker rebuild the published one when given the same history (failing jobs)?"""
    kw = {"split": "all", "min_tests": 1}

    def apfd_by_job(ranker, js=jobs):
        return replay(ranker, js, runs, **kw).set_index("job_id")["apfd"]

    original = apfd_by_job(OriginalOrder())
    untreated = apfd_by_job(FixedOrder("untreated", read_published_orders(folder, "untreated")))
    published_rf = apfd_by_job(FixedOrder("rf", read_published_orders(folder, "recently-failed")))
    optimal = replay_optimal(jobs, runs, **kw).set_index("job_id")["apfd"]
    published_optimal = apfd_by_job(FixedOrder("optimal", read_published_orders(folder, "optimal-failure")))
    alpha = cfg["recently_failed_alpha"]
    rebuilt_rf = apfd_by_job(RecentlyFailed(alpha), jobs[jobs["has_failure"]])
    paper = cfg["paper_apfd"].get(project, {})
    return {
        "project": project,
        "failing jobs": len(original),
        "CI order = published untreated (jobs)": f"{same(original, untreated):.1%}",
        "optimal = published optimal-failure (jobs)": f"{same(optimal, published_optimal):.1%}",
        "paper CI order APFD %": paper.get("original"),
        "published untreated APFD %": round(100 * untreated.mean(), 1),
        "paper prioritized APFD %": paper.get("prioritized"),
        "published recently-failed APFD %": round(100 * published_rf.mean(), 1),
        "ours, failing-job history, APFD %": round(100 * rebuilt_rf.mean(), 1),
        "same APFD as published (jobs)": f"{same(rebuilt_rf, published_rf):.1%}",
    }


def markdown_table(df: pd.DataFrame) -> str:
    """A pipe table without extra dependencies; the index becomes the first column."""
    header = [str(df.index.name or ""), *map(str, df.columns)]
    cells = zip(df.index, df.astype(object).to_numpy(), strict=True)
    rows = [[str(i), *("" if pd.isna(v) else str(v) for v in row)] for i, row in cells]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def render_markdown(
    summary: pd.DataFrame, gate: pd.DataFrame, checks: pd.DataFrame, cfg: dict, split_by: str
) -> str:
    lines = [
        "# E1: baselines",
        "",
        f"Generated by `experiments/e1_baselines.py` from `configs/experiments/e1.yaml`. Split: "
        f"**{cfg['split']}** window, 60/10/30 cuts counted in **{split_by}**; jobs with a failing test "
        f"and at least {cfg['min_tests']} tests. Random is the mean of {cfg['random_seeds']} seeds. "
        "Means over jobs; the offenders subset is in the CSV.",
        "",
        "## Gate 2: P-only against random (and recently-failed)",
        "",
        markdown_table(gate.set_index("project").T),
        "",
        "Pass: P-only has the higher mean APFD and a two-sided Wilcoxon signed-rank p below 0.05 over the "
        "same jobs. A12 is the chance that P-only scores higher on a job (0.5: no difference). Jobs where "
        "both score the same are left out of the test.",
        "",
    ]
    failing = summary[summary["subset"] == "failing"]
    for project, table in failing.groupby("project", sort=False):
        t = table.set_index("ranker")
        out = pd.DataFrame({"jobs": t["jobs"].astype(int)})
        for col, label in SHOWN.items():
            out[label] = t[col] if col == "ttff_s" else 100 * t[col]
        lines += [f"## {project}", "", markdown_table(out.round(1)), ""]
    lines += [
        "## Sanity check (all failing jobs, no split)",
        "",
        markdown_table(checks.set_index("project").T),
        "",
        "The published recently-failed orders use only the failing jobs as history; rebuilt that way, our "
        "ranker gives the same APFD on most jobs. The paper says its history also leaves out builds that "
        "were still running, which needs start and finish times the archive does not include: the likely "
        "source of the rest. The paper's own figures do not reproduce exactly on v1.0. E1 uses the "
        "realistic history instead: every earlier build, passing or failing.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/e1.yaml")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/rtptorrent")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e1_baselines.md")
    ap.add_argument("--per-job", type=Path, default=ROOT / "data/interim/e1_per_job.parquet")
    ap.add_argument("--split-by", choices=["builds", "eligible"])
    ap.add_argument("--projects", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    split_by = args.split_by or cfg["split_by"]
    per_job, checks = [], []
    for p in args.projects or cfg["projects"]:
        jobs = pd.read_parquet(args.processed / p / "jobs.parquet")
        runs = pd.read_parquet(args.processed / p / "test_runs.parquet")
        folder = project_folder(args.raw, p)
        per_job.append(run_project(jobs, runs, folder, cfg, split_by).assign(project=p))
        checks.append(sanity(p, jobs, runs, folder, cfg))
        print(f"{p}: {per_job[-1]['job_id'].nunique()} jobs scored")

    per_job = pd.concat(per_job, ignore_index=True)
    summary = summarize(per_job, by=("project", "ranker"))
    projects = args.projects or cfg["projects"]
    gate = gate2(per_job, [p for p in cfg["gate_projects"] if p in projects])
    print(gate[["project", "Gate 2"]].to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(summary, gate, pd.DataFrame(checks), cfg, split_by))
    summary.assign(split_by=split_by).to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.4f")
    args.per_job.parent.mkdir(parents=True, exist_ok=True)
    per_job.assign(split_by=split_by).to_parquet(args.per_job, index=False)
    print(f"wrote {args.out}, {args.out.with_suffix('.csv').name} and {args.per_job}")


if __name__ == "__main__":
    main()
