"""Phase 1: Gate 1 report from data/processed/ -> results/phase1_join_report.md (+ .csv).

Usage:
  python scripts/join_report.py                 # projects from configs/projects.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.ingest.git_diffs import commit_times  # noqa: E402
from tcp.ingest.join_report import (  # noqa: E402
    date_order_share,
    gate1_checks,
    gate1_metrics,
    render_markdown,
    sample_jobs,
)
from tcp.ingest.rtptorrent import (  # noqa: E402
    compare_builds,
    project_folder,
    read_baseline_builds,
    read_test_csv,
    repo_path,
)


def configured_projects(config: Path) -> list[str]:
    cfg = yaml.safe_load(config.read_text())["projects"]
    return list(dict.fromkeys([cfg["dev"], *cfg.get("main", []), *cfg.get("backups", [])]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/rtptorrent")
    ap.add_argument("--interim", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/phase1_join_report.md")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/projects.yaml")
    ap.add_argument("--projects", nargs="*")
    ap.add_argument("--sample", type=int, default=50)
    args = ap.parse_args()

    projects = args.projects or configured_projects(args.config)
    results = {}
    for p in projects:
        jobs = pd.read_parquet(args.processed / p / "jobs.parquet")
        runs = pd.read_parquet(args.processed / p / "test_runs.parquet")
        meta = json.loads((args.interim / f"{p}_ingest.json").read_text())
        sample = sample_jobs(jobs, n=args.sample)
        times = commit_times(repo_path(args.raw, p), sample["commit_sha"].tolist())
        order = date_order_share([times[s] for s in sample["commit_sha"] if s in times])
        inferred = dict(zip(jobs["job_id"], jobs["build_id"], strict=True))
        folder = project_folder(args.raw, p)
        builds_check = compare_builds(inferred, read_baseline_builds(folder))
        raw_tests = read_test_csv(folder / f"{folder.name}.csv")
        raw_tests = raw_tests[raw_tests["job_id"].isin(set(jobs["job_id"]))]
        results[p] = gate1_metrics(
            jobs,
            runs,
            raw_jobs=meta["raw_jobs"],
            commits_total=meta["commits_total"],
            commits_missing=meta["commits_missing"],
            date_order=order,
            positive_durations=float((raw_tests["duration"] > 0).mean()),
            builds_check=builds_check,
        )
        failed = [k for k, ok in gate1_checks(results[p]).items() if not ok]
        print(f"{p}: Gate 1 {'pass' if not failed else 'FAIL ' + ', '.join(failed)}")

    notes = [
        "Jobs without any commit in tr_all_built_commits.csv are dropped before every count "
        "except the first context row.",
        f"Commit-date order is checked on {args.sample} jobs sampled with seed 0, compared in seq order.",
        "Inferred builds are compared with Travis build ids, which the baseline files give for failing "
        "jobs only. A split build would let a job learn from a sibling running at the same time; a merged "
        "build only hides some history.",
        "Median test classes counts distinct classes per job (a class logged twice in one job counts once).",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(results, notes))
    pd.DataFrame(results).T.rename_axis("project").to_csv(args.out.with_suffix(".csv"))
    print(f"wrote {args.out} and {args.out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
