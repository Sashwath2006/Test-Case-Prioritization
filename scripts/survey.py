"""Phase 1 survey: one row per RTPTorrent project, to pick the projects (see configs/projects.yaml).

Usage:
  python scripts/survey.py --raw data/raw/rtptorrent --out results/phase1_survey.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tcp.ingest.rtptorrent import find_projects, read_test_csv  # noqa: E402

MIN_FAILING_JOBS = 100
MIN_TESTS_PER_JOB = 20
MIN_SPREAD = 5.0


def survey_project(name: str, folder: Path, raw: Path) -> dict:
    df = read_test_csv(folder / f"{folder.name}.csv")
    df["is_fail"] = (df["failures"] + df["errors"]) > 0
    per_job = df.groupby("job_id").agg(n_tests=("test", "nunique"), failed=("is_fail", "any"))
    per_test = df.groupby("test")["duration"].mean()
    p10, p90 = per_test.quantile(0.1), per_test.quantile(0.9)
    spread = float(p90 / p10) if p10 > 0 else float("inf")
    row = {
        "project": name,
        "jobs": len(per_job),
        "failing_jobs": int(per_job["failed"].sum()),
        "failing_job_share": round(per_job["failed"].mean(), 3),
        "median_tests_per_job": float(per_job["n_tests"].median()),
        "distinct_tests": int(df["test"].nunique()),
        "zero_duration_share": round((df["duration"] == 0).mean(), 3),
        "negative_durations": int((df["duration"] < 0).sum()),
        "mean_s_per_test": round(df["duration"].clip(lower=0).mean(), 2),
        "duration_spread_p90_p10": round(spread, 1),
        "has_patches": (folder / f"{folder.name}-patches.csv").exists(),
        "has_repo": (raw / "repo" / folder.name).is_dir(),
    }
    row["meets_criteria"] = (
        row["failing_jobs"] >= MIN_FAILING_JOBS
        and row["median_tests_per_job"] >= MIN_TESTS_PER_JOB
        and row["duration_spread_p90_p10"] > MIN_SPREAD
        and row["has_patches"]
        and row["has_repo"]
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw/rtptorrent"))
    ap.add_argument("--out", type=Path, default=Path("results/phase1_survey.csv"))
    args = ap.parse_args()

    projects = find_projects(args.raw)
    if not projects:
        sys.exit(
            f"No <user>@<project>/<user>@<project>.csv found under {args.raw}. "
            "Run scripts/extract_rtptorrent.py."
        )
    rows = []
    for name, folder in projects.items():
        try:
            rows.append(survey_project(name, folder, args.raw))
            print(f"ok    {name}")
        except Exception as e:  # keep going; report at the end
            print(f"FAIL  {name}: {e}")
    out = pd.DataFrame(rows).sort_values("failing_jobs", ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(out.to_string(index=False))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
