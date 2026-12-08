"""Phase 1: build data/processed/<project>/{jobs,test_runs}.parquet from the unpacked RTPTorrent files.

Usage:
  python scripts/build_data.py                    # projects from configs/projects.yaml
  python scripts/build_data.py --projects HikariCP

For each project: read the shared job-to-commit file, run `git diff --numstat` on every commit (cached in
data/interim/<project>_diffs.parquet, so re-runs are fast), ask Git for the head of jobs that built several
commits, assemble the tables, validate them and write them. Ingest facts the join report needs go to
data/interim/<project>_ingest.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.schema import validate_pair  # noqa: E402
from tcp.ingest.git_diffs import build_diffs, head_commit  # noqa: E402
from tcp.ingest.rtptorrent import (  # noqa: E402
    BUILT_COMMITS,
    build_tables,
    project_folder,
    read_built_commits,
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
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/projects.yaml")
    ap.add_argument("--projects", nargs="*")
    args = ap.parse_args()

    projects = args.projects or configured_projects(args.config)
    test_csvs = {
        p: read_test_csv(project_folder(args.raw, p) / f"{project_folder(args.raw, p).name}.csv")
        for p in projects
    }
    raw_jobs = {p: set(df["job_id"].astype("int64")) for p, df in test_csvs.items()}
    print(f"reading {BUILT_COMMITS} for {len(projects)} projects ...", flush=True)
    built = read_built_commits(args.raw / BUILT_COMMITS, set().union(*raw_jobs.values()))

    for p in projects:
        t0 = time.time()
        repo = repo_path(args.raw, p)
        mine = built[built["job_id"].isin(raw_jobs[p])]
        shas = sorted(set(mine["commit_sha"]))
        print(f"{p}: {len(shas)} commits, git numstat (cached in {args.interim.name}/) ...", flush=True)
        diffs, missing = build_diffs(repo, shas, cache=args.interim / f"{p}_diffs.parquet")
        present = set(diffs["commit_sha"])

        heads, by_set = {}, {}
        for job, group in mine.groupby("job_id")["commit_sha"]:
            commits = sorted(set(group) & present) or sorted(set(group))
            if len(commits) > 1:
                key = tuple(commits)
                if key not in by_set:
                    by_set[key] = head_commit(repo, commits)
                heads[job] = by_set[key]

        jobs, runs = build_tables(args.raw, p, built, diffs=diffs, heads=heads)
        validate_pair(jobs, runs)
        out = args.out / p
        out.mkdir(parents=True, exist_ok=True)
        jobs.to_parquet(out / "jobs.parquet", index=False)
        runs.to_parquet(out / "test_runs.parquet", index=False)
        meta = {
            "project": p,
            "raw_jobs": len(raw_jobs[p]),
            "commits_total": len(shas),
            "commits_missing": len(set(missing) | (set(shas) - present)),
            "multi_commit_jobs": len(heads),
        }
        args.interim.mkdir(parents=True, exist_ok=True)
        (args.interim / f"{p}_ingest.json").write_text(json.dumps(meta, indent=2))
        print(
            f"{p}: {len(jobs)} jobs ({jobs['has_failure'].sum()} failing), "
            f"{jobs['build_id'].nunique()} builds, {len(runs)} test runs -> {out}  [{time.time() - t0:.0f}s]",
            flush=True,
        )


if __name__ == "__main__":
    main()
