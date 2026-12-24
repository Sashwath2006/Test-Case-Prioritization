"""Command line interface for TCP.

Research mode:
  tcp rank --build <id> [--project okhttp] [--json]
    Rank tests for a specific build using pre-processed RTPTorrent data.

OSS / community mode:
  tcp init   [--history-dir .tcp/] [--project NAME]
    Initialise a new TCP history directory for a project.

  tcp observe --reports DIR [--format junit|pytest-json|csv]
              [--commit SHA] [--history-dir .tcp/] [--auto-git]
    Ingest a completed CI run's test reports into the history.

  tcp rank   --reports DIR [--format text|json|paths|pytest]
              [--commit SHA] [--history-dir .tcp/] [--auto-git]
    Rank tests for the upcoming build using accumulated history.

  tcp status [--history-dir .tcp/]
    Show history size and project info.
"""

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
    p = argparse.ArgumentParser(
        prog="tcp",
        description="Cost-aware ML test-case prioritization.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # ------------------------------------------------------------------
    # Research mode + OSS mode: tcp rank
    # ------------------------------------------------------------------
    r = sub.add_parser("rank", help="rank tests (research: --build N; OSS: --reports DIR)")
    r.add_argument("--build", type=int, default=None, help="[research] build_id to rank")
    r.add_argument("--project", default="okhttp", help="[research] project name (default: okhttp)")
    r.add_argument("--job", type=int, default=None, help="optional job_id filter within the build")
    r.add_argument("--top", type=int, default=None, help="show only the top N ranked tests")
    r.add_argument("--json", action="store_true", help="[research] output JSON")
    r.add_argument("--processed", type=Path, default=root / "data/processed")
    r.add_argument("--raw", type=Path, default=root / "data/raw/rtptorrent")
    r.add_argument("--interim", type=Path, default=root / "data/interim")
    r.add_argument("--weights", type=Path, default=root / "results/e2_tuned_weights.csv")
    r.add_argument("--config", type=Path, default=root / "configs/experiments/e2.yaml")
    # OSS-mode additions to rank
    r.add_argument(
        "--reports", type=Path, default=None, help="[OSS] directory of test-report files from the last run"
    )
    r.add_argument(
        "--output-format",
        choices=["text", "json", "paths", "pytest"],
        default="paths",
        dest="output_format",
        help="[OSS] output format (default: paths)",
    )
    r.add_argument(
        "--history-dir", type=Path, default=Path(".tcp"), help="[OSS] TCP history directory (default: .tcp/)"
    )
    r.add_argument(
        "--report-format",
        choices=["junit", "pytest-json", "csv"],
        default="junit",
        help="[OSS] input report format (default: junit)",
    )
    r.add_argument("--commit", default="", help="[OSS] current Git commit SHA")
    r.add_argument(
        "--auto-git", action="store_true", help="[OSS] auto-detect commit SHA and changed files from git"
    )
    r.add_argument(
        "--tests",
        type=Path,
        default=None,
        help="[OSS] file with test IDs to rank (one per line); omit to use history",
    )

    # ------------------------------------------------------------------
    # OSS: tcp init
    # ------------------------------------------------------------------
    ini = sub.add_parser("init", help="initialise a TCP history directory")
    ini.add_argument(
        "--history-dir", type=Path, default=Path(".tcp"), help="directory to create (default: .tcp/)"
    )
    ini.add_argument("--project", default="default", help="project name")
    ini.add_argument(
        "--test-id-level",
        choices=["class", "method"],
        default="class",
        help="test-id granularity (default: class)",
    )

    # ------------------------------------------------------------------
    # OSS: tcp observe
    # ------------------------------------------------------------------
    obs = sub.add_parser("observe", help="ingest a completed CI run into the history")
    obs.add_argument(
        "--reports", type=Path, required=True, help="directory of test-report files (or single file)"
    )
    obs.add_argument(
        "--format",
        choices=["junit", "pytest-json", "csv"],
        default="junit",
        help="report format (default: junit)",
    )
    obs.add_argument(
        "--history-dir", type=Path, default=Path(".tcp"), help="TCP history directory (default: .tcp/)"
    )
    obs.add_argument("--commit", default="", help="Git commit SHA that was tested")
    obs.add_argument(
        "--auto-git", action="store_true", help="auto-detect commit SHA and changed files from git"
    )

    # ------------------------------------------------------------------
    # OSS: tcp status
    # ------------------------------------------------------------------
    sta = sub.add_parser("status", help="show TCP history size and project info")
    sta.add_argument(
        "--history-dir", type=Path, default=Path(".tcp"), help="TCP history directory (default: .tcp/)"
    )

    return p


def main(argv: Sequence[str] | None = None) -> int:  # noqa: C901
    parser = build_parser()
    args = parser.parse_args(argv)

    # ------------------------------------------------------------------
    # tcp rank
    # ------------------------------------------------------------------
    if args.cmd == "rank":
        # OSS mode: --reports flag triggers community workflow
        if args.reports is not None:
            return _cmd_rank_oss(args)

        # Research mode: --build required
        if args.build is None:
            print(
                "error: --build is required in research mode (or use --reports for OSS mode)", file=sys.stderr
            )
            return 2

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

    # ------------------------------------------------------------------
    # tcp init
    # ------------------------------------------------------------------
    if args.cmd == "init":
        from tcp.integrations.oss_state import OSSState

        history_dir: Path = args.history_dir
        state = OSSState.init(
            history_dir,
            project=args.project,
            test_id_level=args.test_id_level,
        )
        print(f"Initialised TCP history at {history_dir.resolve()}")
        print(f"  project       : {state.config.project}")
        print(f"  test_id_level : {state.config.test_id_level}")
        print(
            f"  weights       : alpha={state.config.alpha} beta={state.config.beta} "
            f"gamma={state.config.gamma} eps={state.config.eps}"
        )
        return 0

    # ------------------------------------------------------------------
    # tcp observe
    # ------------------------------------------------------------------
    if args.cmd == "observe":
        return _cmd_observe(args)

    # ------------------------------------------------------------------
    # tcp status
    # ------------------------------------------------------------------
    if args.cmd == "status":
        from tcp.integrations.oss_state import OSSState

        state = OSSState.load(args.history_dir)
        print(f"TCP history: {args.history_dir.resolve()}")
        print(f"  project     : {state.config.project}")
        print(f"  builds      : {state.n_builds}")
        print(f"  tests seen  : {state.n_tests_seen}")
        print(
            f"  weights     : alpha={state.config.alpha} beta={state.config.beta} "
            f"gamma={state.config.gamma} eps={state.config.eps}"
        )
        return 0

    return 1


# ---------------------------------------------------------------------------
# OSS command helpers
# ---------------------------------------------------------------------------


def _load_records(reports: Path, fmt: str, level: str = "class") -> list[dict]:
    """Load test records from a report file/directory, with test ids at ``level``."""
    if fmt == "junit":
        from tcp.ingest.junit_xml import parse_report_dir, parse_report_file

        if reports.is_dir():
            return parse_report_dir(reports, level=level)  # type: ignore[arg-type]
        return parse_report_file(reports, level=level)  # type: ignore[arg-type]
    if fmt == "pytest-json":
        from tcp.ingest.pytest_json import parse_report_log

        return parse_report_log(reports, level=level)  # type: ignore[arg-type]
    if fmt == "csv":
        from tcp.ingest.generic_csv import parse_csv

        return parse_csv(reports)
    raise ValueError(f"unknown format: {fmt!r}")


def _resolve_git_info(args: Any) -> dict:
    """Return git metadata from --commit/--auto-git flags."""
    if args.auto_git:
        from tcp.integrations.oss_state import get_git_info

        info = get_git_info()
        if args.commit:
            info["commit_sha"] = args.commit
        return info
    return {
        "commit_sha": args.commit,
        "parent_sha": None,
        "changed_files": [],
        "lines_added": 0,
        "lines_deleted": 0,
    }


def _cmd_observe(args: Any) -> int:
    from tcp.integrations.oss_state import OSSState

    state = OSSState.load(args.history_dir)
    records = _load_records(args.reports, args.format, state.config.test_id_level)
    if not records:
        print(f"warning: no test records found in {args.reports}", file=sys.stderr)
        return 0

    git = _resolve_git_info(args)
    state.observe(
        records,
        commit_sha=git.get("commit_sha", ""),
        parent_sha=git.get("parent_sha"),
        changed_files=git.get("changed_files", []),
        lines_added=int(git.get("lines_added", 0)),
        lines_deleted=int(git.get("lines_deleted", 0)),
    )
    state.save()
    n_failed = sum(1 for r in records if r["failed"])
    print(
        f"Observed {len(records)} tests ({n_failed} failed) → {args.history_dir} (builds: {state.n_builds})",
        file=sys.stderr,
    )
    return 0


def _cmd_rank_oss(args: Any) -> int:  # noqa: C901
    from tcp.integrations.oss_state import OSSState

    # 1. Observe the last run's reports to update history
    state = OSSState.load(args.history_dir)
    records = _load_records(args.reports, args.report_format, state.config.test_id_level)
    git = _resolve_git_info(args)
    if records:
        state.observe(
            records,
            commit_sha=git.get("commit_sha", ""),
            parent_sha=git.get("parent_sha"),
            changed_files=git.get("changed_files", []),
            lines_added=int(git.get("lines_added", 0)),
            lines_deleted=int(git.get("lines_deleted", 0)),
        )
        state.save()

    # 2. Determine the test IDs to rank for the upcoming build
    if args.tests is not None:
        test_ids = [line.strip() for line in args.tests.read_text().splitlines() if line.strip()]
    elif not state._runs.empty:
        # Use all test IDs ever seen
        test_ids = sorted(state._runs["test_id"].unique().tolist())
    else:
        print("warning: no history and no --tests file; nothing to rank", file=sys.stderr)
        return 0

    if args.top:
        test_ids = test_ids[: args.top]

    # 3. Rank
    ranked = state.rank(
        test_ids,
        commit_sha=git.get("commit_sha", ""),
        changed_files=git.get("changed_files"),
    )

    # 4. Output
    fmt = args.output_format
    if fmt == "paths":
        print("\n".join(ranked))
    elif fmt == "pytest":
        print(" ".join(ranked))
    elif fmt == "json":
        payload = {"ranked_tests": ranked, "total": len(ranked)}
        print(json.dumps(payload, indent=2))
    else:  # text
        for i, tid in enumerate(ranked, 1):
            print(f"{i:>4}  {tid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
