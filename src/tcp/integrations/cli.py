"""Command line: `tcp rank --build <id>` ranks a build's tests with one-line explanations."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from tcp.core.eval.harness import PRE_RUN_JOB_COLUMNS, PRE_RUN_TEST_COLUMNS
from tcp.core.explain.explain import RankedTest, explain_job
from tcp.core.fusion.engine import FusionRanker, FusionWeights
from tcp.core.models.failure_model import FailureModel
from tcp.core.signals.change import TestChange
from tcp.core.signals.cost import TestCost
from tcp.ingest.change_context import load_change_context
from tcp.ingest.rtptorrent import repo_path

DEFAULT_WEIGHTS = FusionWeights(alpha=1.0, beta=0.5, gamma=0.25, eps=1e-3)


def _default_root() -> Path:
    return Path(__file__).resolve().parents[3]


def load_project_weights(
    project: str,
    weights_csv: Path,
    *,
    arm: str = "p_r_c",
) -> tuple[FusionWeights, str]:
    """Load validation-tuned weights for `project` from CSV, falling back to `DEFAULT_WEIGHTS`."""
    if weights_csv.exists():
        df = pd.read_csv(weights_csv)
        match = df[(df["project"] == project) & (df["ranker"] == arm)]
        if not match.empty:
            row = match.iloc[0]
            return (
                FusionWeights(
                    alpha=float(row["alpha"]),
                    beta=float(row["beta"]),
                    gamma=float(row["gamma"]),
                    eps=float(row["eps"]),
                ),
                "tuned",
            )
    return DEFAULT_WEIGHTS, "default"


def _load_failure_model_cfg(config_path: Path) -> dict[str, Any]:
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text())
        if isinstance(cfg, dict) and "failure_model" in cfg:
            return dict(cfg["failure_model"])
    return {"retrain_every": 50, "min_failures": 10}


def rank_build(
    project: str,
    build_id: int,
    *,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    weights: FusionWeights,
    fm_cfg: dict[str, Any] | None = None,
    change_context: Any = None,
    job_id: int | None = None,
    top_n: int | None = None,
) -> dict[str, Any]:
    """Replay strictly builds with `build_seq < target_build_seq`, then rank `build_id`."""
    target_jobs = jobs[jobs["build_id"] == build_id].sort_values("job_id")
    if target_jobs.empty:
        raise KeyError(f"build_id {build_id} not found for project {project!r}")
    if job_id is not None:
        target_jobs = target_jobs[target_jobs["job_id"] == job_id]
        if target_jobs.empty:
            raise KeyError(f"job_id {job_id} not found in build_id {build_id} for project {project!r}")

    target_build_seq = int(target_jobs["build_seq"].iloc[0])
    prior_jobs = jobs[jobs["build_seq"] < target_build_seq].sort_values(["build_seq", "job_id"])
    prior_runs = runs[runs["job_id"].isin(prior_jobs["job_id"])].sort_values(["job_id", "orig_index"])

    ranker = FusionRanker(
        name="p_r_c",
        weights=weights,
        failure_model=FailureModel(**(fm_cfg or {})),
        change_signal=TestChange(),
        cost_signal=TestCost(),
        change_context=change_context,
    )

    if not prior_jobs.empty:
        build_of_run = prior_runs["job_id"].map(
            dict(zip(prior_jobs["job_id"], prior_jobs["build_seq"], strict=True))
        )
        runs_of_build = dict(tuple(prior_runs.groupby(build_of_run, sort=False)))
        empty_runs = prior_runs.iloc[:0]
        for b_seq, build_df in prior_jobs.groupby("build_seq", sort=True):
            ranker.observe(build_df, runs_of_build.get(int(b_seq), empty_runs))

    pre_job_cols = [c for c in PRE_RUN_JOB_COLUMNS if c in target_jobs.columns]
    pre_test_cols = list(PRE_RUN_TEST_COLUMNS)
    target_runs = runs[runs["job_id"].isin(target_jobs["job_id"])].sort_values(["job_id", "orig_index"])
    runs_of_target = dict(tuple(target_runs.groupby("job_id", sort=False)))

    ranked_jobs: list[dict[str, Any]] = []
    for row_idx in target_jobs.index:
        job_row = target_jobs.loc[row_idx]
        jid = int(job_row["job_id"])
        j_runs = runs_of_target.get(jid)
        if j_runs is None or j_runs.empty:
            continue
        tests = j_runs[pre_test_cols].reset_index(drop=True)
        pre_job = job_row[pre_job_cols].to_dict()
        explained: list[RankedTest] = explain_job(pre_job, tests, ranker)
        if top_n is not None and top_n > 0:
            explained = explained[:top_n]
        changed = [str(f) for f in (job_row["changed_files"] if job_row["changed_files"] is not None else ())]
        ranked_jobs.append(
            {
                "job_id": jid,
                "commit_sha": str(job_row["commit_sha"]),
                "changed_files_count": len(changed),
                "total_tests": len(tests),
                "tests": explained,
            }
        )

    return {
        "project": project,
        "build_id": int(build_id),
        "build_seq": target_build_seq,
        "jobs": ranked_jobs,
    }


def _format_text(result: dict[str, Any], weights: FusionWeights, weight_source: str) -> str:
    lines = [
        f"Project: {result['project']} | build {result['build_id']} "
        f"(build_seq {result['build_seq']}) | weights ({weight_source}): "
        f"alpha={weights.alpha} beta={weights.beta} gamma={weights.gamma} eps={weights.eps}",
    ]
    for job in result["jobs"]:
        lines.append("")
        lines.append(
            f"Job {job['job_id']} | commit {job['commit_sha'][:8]} | "
            f"{job['total_tests']} tests | {job['changed_files_count']} changed files"
        )
        tests: list[RankedTest] = job["tests"]
        if not tests:
            lines.append("  (no tests)")
            continue
        id_width = max(len("test_id"), *(len(t.test_id) for t in tests))
        lines.append(f"  {'rank':>4} | {'score':>7} | {'test_id':<{id_width}} | reason")
        lines.append(f"  {'-' * 4}-+-{'-' * 7}-+-{'-' * id_width}-+-{'-' * 40}")
        for t in tests:
            lines.append(f"  {t.rank:>4} | {t.score:>7.3f} | {t.test_id:<{id_width}} | {t.reason}")
    return "\n".join(lines)


def _format_json(result: dict[str, Any], weights: FusionWeights, weight_source: str) -> str:
    payload = {
        "project": result["project"],
        "build_id": result["build_id"],
        "build_seq": result["build_seq"],
        "weights": {
            "source": weight_source,
            "alpha": weights.alpha,
            "beta": weights.beta,
            "gamma": weights.gamma,
            "eps": weights.eps,
        },
        "jobs": [
            {
                "job_id": j["job_id"],
                "commit_sha": j["commit_sha"],
                "changed_files_count": j["changed_files_count"],
                "total_tests": j["total_tests"],
                "tests": [t.to_dict() for t in j["tests"]],
            }
            for j in result["jobs"]
        ],
    }
    return json.dumps(payload, indent=2)


def build_parser() -> argparse.ArgumentParser:
    root = _default_root()
    p = argparse.ArgumentParser(prog="tcp")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank", help="rank tests for a build with one-line explanations")
    r.add_argument("--build", type=int, required=True, help="build_id to rank")
    r.add_argument("--project", default="okhttp", help="project name (default: okhttp)")
    r.add_argument("--job", type=int, default=None, help="optional job_id filter within the build")
    r.add_argument("--top", type=int, default=None, help="show only the top N ranked tests per job")
    r.add_argument("--json", action="store_true", help="output JSON instead of a formatted table")
    r.add_argument("--processed", type=Path, default=root / "data/processed")
    r.add_argument("--raw", type=Path, default=root / "data/raw/rtptorrent")
    r.add_argument("--interim", type=Path, default=root / "data/interim")
    r.add_argument("--weights", type=Path, default=root / "results/e2_tuned_weights.csv")
    r.add_argument("--config", type=Path, default=root / "configs/experiments/e2.yaml")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "rank":
        proj_dir = args.processed / args.project
        jobs_path = proj_dir / "jobs.parquet"
        runs_path = proj_dir / "test_runs.parquet"
        if not jobs_path.exists() or not runs_path.exists():
            print(f"error: processed data not found at {proj_dir}", file=sys.stderr)
            return 2

        jobs = pd.read_parquet(jobs_path)
        runs = pd.read_parquet(runs_path)
        weights, weight_source = load_project_weights(args.project, args.weights)
        fm_cfg = _load_failure_model_cfg(args.config)

        ctx = None
        if args.raw.exists():
            try:
                repo = repo_path(args.raw, args.project)
                if repo.exists():
                    ctx = load_change_context(repo, jobs, runs, args.interim, args.project)
            except KeyError:
                ctx = None

        try:
            result = rank_build(
                args.project,
                args.build,
                jobs=jobs,
                runs=runs,
                weights=weights,
                fm_cfg=fm_cfg,
                change_context=ctx,
                job_id=args.job,
                top_n=args.top,
            )
        except KeyError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if args.json:
            print(_format_json(result, weights, weight_source))
        else:
            print(_format_text(result, weights, weight_source))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
