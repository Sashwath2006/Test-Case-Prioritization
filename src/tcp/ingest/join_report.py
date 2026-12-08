"""Gate 1 numbers for one project: does the joined data (test results + commits + changes) hold up?

Criteria (docs/PLAN.md, Phase 1): commits found in repo >= 95% · jobs with a diff >= 70% · failing jobs
>= 100 · median test classes per job >= 20 · durations > 0 s >= 80% (in the raw CSV: the schema floors
durations at 0.01 s) · duration spread p90/p10 > 5x · jobs in commit-date order >= 90% (on a sample) ·
no Travis build split by the build inference (that would leak a sibling job's result).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from tcp.core.schema import MIN_DURATION_S

GATE1: dict[str, tuple[str, float]] = {
    "commits_in_repo": (">=", 0.95),
    "jobs_with_diff": (">=", 0.70),
    "failing_jobs": (">=", 100),
    "median_tests_per_job": (">=", 20),
    "positive_durations": (">=", 0.80),
    "duration_spread": (">", 5.0),
    "commit_date_order": (">=", 0.90),
    "split_builds": ("<=", 0),
}

LABELS = {
    "commits_in_repo": "commits found in repo",
    "jobs_with_diff": "jobs with changed files",
    "failing_jobs": "failing jobs",
    "median_tests_per_job": "median test classes per job",
    "positive_durations": "durations > 0 s (raw CSV)",
    "duration_spread": "duration spread p90/p10",
    "commit_date_order": "sampled jobs in commit-date order",
    "split_builds": "Travis builds split by the inference",
}


def date_order_share(times_in_seq_order: Sequence[int]) -> float:
    """Share of neighbouring pairs (in seq order) whose commit time does not go backwards."""
    t = np.asarray(times_in_seq_order, dtype=float)
    if t.size < 2:
        return float("nan")
    return float((np.diff(t) >= 0).mean())


def sample_jobs(jobs: pd.DataFrame, n: int = 50, seed: int = 0) -> pd.DataFrame:
    """A reproducible sample of jobs, returned in seq order."""
    return jobs.sample(n=min(n, len(jobs)), random_state=seed).sort_values("seq")


def gate1_metrics(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    raw_jobs: int,
    commits_total: int,
    commits_missing: int,
    date_order: float,
    positive_durations: float,
    builds_check: dict[str, float],
) -> dict[str, float]:
    """Gate 1 numbers plus context for the report. `positive_durations` comes from the raw CSV, because
    test_runs floors durations at 0.01 s; `builds_check` is rtptorrent.compare_builds' result."""
    per_test = runs.groupby("test_id")["duration_s"].mean()
    p10, p90 = per_test.quantile(0.1), per_test.quantile(0.9)
    n_builds = jobs["build_id"].nunique()
    return {
        "raw_jobs": raw_jobs,
        "jobs": len(jobs),
        "jobs_kept": len(jobs) / raw_jobs if raw_jobs else float("nan"),
        "builds": n_builds,
        "jobs_per_build": len(jobs) / n_builds if n_builds else float("nan"),
        "build_agreement": builds_check["agreement"],
        "split_builds": builds_check["split_builds"],
        "merged_builds": builds_check["merged_builds"],
        "commits_in_repo": 1 - commits_missing / commits_total if commits_total else float("nan"),
        "jobs_with_diff": float(jobs["changed_files"].map(len).gt(0).mean()),
        "failing_jobs": int(jobs["has_failure"].sum()),
        "failing_offenders": int((jobs["has_failure"] & jobs["is_offender"]).sum()),
        "pr_jobs": int(jobs["is_pr"].sum()),
        "median_tests_per_job": float(jobs["n_tests"].median()),
        "positive_durations": positive_durations,
        "runs_above_floor": float((runs["duration_s"] > MIN_DURATION_S).mean()),
        "duration_spread": float(p90 / p10) if p10 > 0 else float("inf"),
        "commit_date_order": date_order,
    }


def gate1_checks(metrics: dict[str, float]) -> dict[str, bool]:
    """Pass/fail per Gate 1 criterion (a NaN never passes)."""
    out = {}
    for key, (op, bar) in GATE1.items():
        v = metrics[key]
        out[key] = bool(v >= bar) if op == ">=" else bool(v > bar) if op == ">" else bool(v <= bar)
    return out


def _fmt(key: str, v: float) -> str:
    if key in {"failing_jobs", "failing_offenders", "pr_jobs", "raw_jobs", "jobs", "builds"} | {
        "split_builds",
        "merged_builds",
    }:
        return f"{int(v):,}"
    if key in {"median_tests_per_job"}:
        return f"{v:g}"
    if key in {"duration_spread", "jobs_per_build"}:
        return f"{v:,.1f}" + ("x" if key == "duration_spread" else "")
    return "n/a" if v != v else f"{v:.1%}"


def render_markdown(results: dict[str, dict[str, float]], notes: Sequence[str] = ()) -> str:
    """One table: Gate 1 criteria as rows, projects as columns, then context rows."""
    projects = list(results)
    checks = {p: gate1_checks(results[p]) for p in projects}
    head = "| Criterion | Bar | " + " | ".join(projects) + " |"
    sep = "| --- | --- | " + " | ".join("---" for _ in projects) + " |"
    lines = ["# Phase 1 join report", "", "## Gate 1", "", head, sep]
    for key, (op, bar) in GATE1.items():
        bar_s = f"{op} {bar:g}" if bar >= 1 or bar == 0 else f"{op} {bar:.0%}"
        cells = [f"{_fmt(key, results[p][key])} {'pass' if checks[p][key] else '**FAIL**'}" for p in projects]
        lines.append(f"| {LABELS[key]} | {bar_s} | " + " | ".join(cells) + " |")
    verdict = ["**pass**" if all(checks[p].values()) else "**fail**" for p in projects]
    lines.append("| **Gate 1** | all | " + " | ".join(verdict) + " |")
    lines += [
        "",
        "## Context",
        "",
        "| | " + " | ".join(projects) + " |",
        "| --- | " + " | ".join("---" for _ in projects) + " |",
    ]
    context = {
        "raw_jobs": "jobs in the test CSV",
        "jobs": "jobs kept (have a commit)",
        "jobs_kept": "share kept",
        "builds": "builds (inferred)",
        "jobs_per_build": "jobs per build",
        "build_agreement": "inferred builds matching Travis build ids",
        "merged_builds": "Travis builds merged (same commits, moments apart; harmless)",
        "runs_above_floor": "test runs above the 0.01 s floor",
        "failing_offenders": "failing jobs that are offenders",
        "pr_jobs": "pull-request jobs",
    }
    for key, label in context.items():
        lines.append(f"| {label} | " + " | ".join(_fmt(key, results[p][key]) for p in projects) + " |")
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"
