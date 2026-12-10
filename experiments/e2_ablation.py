"""E2 (Phase 3): ablation of P, R, and C + R-component breakdown -> results/e2_ablation.{md,csv}.

Tunes fusion weights (alpha=1.0, beta, gamma, eps) strictly on the 10% validation split,
then evaluates on the 30% test split with exact E1 parity (same split boundaries, XGBoost
settings, and harness replay). Logs per-job latency (ms/job), APFD, APFDc, TTFF, budget recall
(10/25/50%), and paired Wilcoxon + Vargha-Delaney A12 comparisons against P-only and
recently-failed on both `failing` and `offenders` subsets.

Usage:
  python experiments/e2_ablation.py --projects HikariCP
  python experiments/e2_ablation.py
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.core.eval.baselines import RecentlyFailed  # noqa: E402
from tcp.core.eval.harness import (  # noqa: E402
    DEFAULT_FRACTIONS,
    assign_splits,
    eligible,
    replay,
    replay_optimal,
    summarize,
)
from tcp.core.eval.stats import compare  # noqa: E402
from tcp.core.fusion.engine import (  # noqa: E402
    FusionRanker,
    FusionWeights,
    ValidationRecord,
    tune_fusion_weights,
)
from tcp.core.models.failure_model import FailureModel  # noqa: E402
from tcp.core.signals.change import CHANGE_FEATURES, NAME_MATCH_FEATURE, TestChange  # noqa: E402
from tcp.core.signals.cost import TestCost  # noqa: E402
from tcp.ingest.change_context import load_change_context  # noqa: E402
from tcp.ingest.rtptorrent import repo_path  # noqa: E402

MAIN_RANKERS: tuple[str, ...] = (
    "recently_failed",
    "p_only",
    "p_r",
    "p_c",
    "p_r_c",
    "optimal",
)

R_SUB_ABLATIONS: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("p_r_co_change", ("co_change",), False),
    ("p_r_bm25", ("bm25_sim",), False),
    ("p_r_co_failure", ("co_failure",), False),
    ("p_r_path", ("path_sim",), False),
    ("p_r_naming", (*CHANGE_FEATURES, NAME_MATCH_FEATURE), True),
)


class TimedRanker:
    """Wraps any Ranker to record per-job `order()` latency in milliseconds."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.name = inner.name
        self.latencies_ms: dict[int, float] = {}

    def order(self, job: Mapping[str, Any], tests: pd.DataFrame) -> Sequence[int]:
        t0 = time.perf_counter()
        ord_idx = self.inner.order(job, tests)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.latencies_ms[int(job["job_id"])] = elapsed_ms
        return ord_idx

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        self.inner.observe(jobs, runs)


def load_naming_patterns(path: Path) -> list[str]:
    data = yaml.safe_load(path.read_text())
    return [str(p) for p in data.get("test_patterns", [])]


def collect_validation_bundle(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    fm_cfg: Mapping[str, Any],
    change_context: Any,
    cost_stat: str,
    naming_patterns: Sequence[str],
    split_by: str,
    min_tests: int,
) -> tuple[list[ValidationRecord], dict[str, list[ValidationRecord]]]:
    """Collect validation (P, R, C) records once, plus per-component R sub-ablation records.

    Computes P and C once over `train + validation`, and computes the full 5-column R matrix
    (4 language-neutral components + optional name_match) once so each R sub-ablation can tune
    its own (beta, eps) strictly on validation without re-running XGBoost.
    """
    jobs_sorted = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    labels = assign_splits(jobs_sorted, DEFAULT_FRACTIONS, split_by=split_by, min_tests=min_tests)
    val_scored = (labels == "validation") & eligible(jobs_sorted, min_tests)
    if not val_scored.any():
        raise ValueError("no eligible validation jobs found")

    last_val_build = int(jobs_sorted.loc[val_scored, "build_seq"].max())
    runs_filtered = runs[runs["job_id"].isin(jobs_sorted["job_id"])].sort_values(["job_id", "orig_index"])
    runs_of = dict(tuple(runs_filtered.groupby("job_id", sort=False)))
    build_of_run = runs_filtered["job_id"].map(
        dict(zip(jobs_sorted["job_id"], jobs_sorted["build_seq"], strict=True))
    )
    runs_of_build = dict(tuple(runs_filtered.groupby(build_of_run, sort=False)))
    empty_runs = runs_filtered.iloc[:0]

    p_model = FailureModel(**fm_cfg)
    r_signal = TestChange(use_naming_rules=True, naming_patterns=naming_patterns)
    c_signal = TestCost()
    feat_names = r_signal.feature_names

    main_records: list[ValidationRecord] = []
    sub_records: dict[str, list[ValidationRecord]] = {name: [] for name, _, _ in R_SUB_ABLATIONS}
    comp_indices = {name: [feat_names.index(c) for c in comps] for name, comps, _ in R_SUB_ABLATIONS}
    lang_neutral_indices = [feat_names.index(c) for c in CHANGE_FEATURES]

    scored_at = val_scored.to_numpy()
    for build_seq, build in jobs_sorted.groupby("build_seq", sort=True):
        b_int = int(build_seq)
        if b_int > last_val_build:
            break
        for i in build.index[scored_at[build.index]]:
            job = jobs_sorted.loc[i].to_dict()
            j_runs = runs_of[job["job_id"]]
            test_ids = j_runs["test_id"].tolist()
            sha = str(job["commit_sha"])

            p = np.asarray(p_model.predict(test_ids, b_int), dtype=float)
            r_mat = r_signal.features(
                job,
                test_ids,
                diff_tokens=change_context.diff_tokens(sha) if change_context is not None else None,
                test_paths=change_context.test_paths(sha) if change_context is not None else None,
                test_token_counts=(
                    change_context.test_token_counts(sha) if change_context is not None else None
                ),
            )
            c = np.asarray(c_signal.estimate(test_ids, b_int, stat=cost_stat), dtype=float)
            failed = j_runs["failed"].to_numpy(dtype=bool)
            durations = j_runs["duration_s"].to_numpy(dtype=float)
            jid = int(job["job_id"])

            main_records.append(
                ValidationRecord(
                    job_id=jid,
                    build_seq=b_int,
                    p=p,
                    r=r_mat[:, lang_neutral_indices].mean(axis=1),
                    c=c,
                    failed=failed,
                    durations=durations,
                )
            )
            for name, _, _ in R_SUB_ABLATIONS:
                sub_records[name].append(
                    ValidationRecord(
                        job_id=jid,
                        build_seq=b_int,
                        p=p,
                        r=r_mat[:, comp_indices[name]].mean(axis=1),
                        c=c,
                        failed=failed,
                        durations=durations,
                    )
                )

        b_runs = runs_of_build.get(b_int, empty_runs)
        p_model.observe(build, b_runs)
        r_signal.observe(build, b_runs)
        c_signal.observe(b_runs, b_int)

    return main_records, sub_records


def _boundary_flags(weights: FusionWeights, weight_grid: Sequence[float], eps_grid: Sequence[float]) -> str:
    flags: list[str] = []
    w_lo, w_hi = min(weight_grid), max(weight_grid)
    e_lo, e_hi = min(eps_grid), max(eps_grid)
    if weights.beta > 0:
        if np.isclose(weights.beta, w_lo):
            flags.append(f"beta=min({w_lo})")
        elif np.isclose(weights.beta, w_hi):
            flags.append(f"beta=max({w_hi})")
        if np.isclose(weights.eps, e_lo):
            flags.append(f"eps=min({e_lo})")
        elif np.isclose(weights.eps, e_hi):
            flags.append(f"eps=max({e_hi})")
    if weights.gamma > 0:
        if np.isclose(weights.gamma, w_lo):
            flags.append(f"gamma=min({w_lo})")
        elif np.isclose(weights.gamma, w_hi):
            flags.append(f"gamma=max({w_hi})")
    return ", ".join(flags) if flags else "interior"


def _replay_timed(
    ranker: Any,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    split: str,
    split_by: str,
    min_tests: int,
) -> pd.DataFrame:
    timed = TimedRanker(ranker)
    df = replay(timed, jobs, runs, split=split, split_by=split_by, min_tests=min_tests)
    df["latency_ms"] = df["job_id"].map(timed.latencies_ms).astype(float)
    return df


def run_project(
    project: str,
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    change_context: Any,
    cfg: Mapping[str, Any],
    naming_patterns: Sequence[str],
    split_by: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune weights on validation and evaluate all E2 arms + R sub-ablations on test."""
    fm_cfg = cfg["failure_model"]
    t_cfg = cfg["tuning"]
    weight_grid = [float(x) for x in t_cfg["weight_grid"]]
    eps_grid = [float(x) for x in t_cfg["eps_grid"]]
    default_eps = float(t_cfg["default_eps"])
    metric = str(t_cfg["metric"])
    cost_stat = str(cfg["cost_stat"])
    min_tests = int(cfg["min_tests"])
    split = str(cfg["split"])

    main_val, sub_val = collect_validation_bundle(
        jobs,
        runs,
        fm_cfg=fm_cfg,
        change_context=change_context,
        cost_stat=cost_stat,
        naming_patterns=naming_patterns,
        split_by=split_by,
        min_tests=min_tests,
    )

    tuned_rows: list[dict[str, Any]] = []
    weights_map: dict[str, FusionWeights] = {}

    w_pr, tbl_pr = tune_fusion_weights(
        main_val, betas=weight_grid, gammas=(0.0,), eps_values=eps_grid, metric=metric
    )
    w_pc, tbl_pc = tune_fusion_weights(
        main_val, betas=(0.0,), gammas=weight_grid, eps_values=(default_eps,), metric=metric
    )
    w_prc, tbl_prc = tune_fusion_weights(
        main_val, betas=weight_grid, gammas=weight_grid, eps_values=eps_grid, metric=metric
    )
    weights_map["p_r"] = w_pr
    weights_map["p_c"] = w_pc
    weights_map["p_r_c"] = w_prc

    for arm, w, tbl in (("p_r", w_pr, tbl_pr), ("p_c", w_pc, tbl_pc), ("p_r_c", w_prc, tbl_prc)):
        tuned_rows.append(
            {
                "project": project,
                "ranker": arm,
                "alpha": w.alpha,
                "beta": w.beta,
                "gamma": w.gamma,
                "eps": w.eps,
                "val_apfdc": float(tbl.iloc[0]["val_apfdc"]),
                "val_apfd": float(tbl.iloc[0]["val_apfd"]),
                "boundary_flag": _boundary_flags(w, weight_grid, eps_grid),
            }
        )

    for name, _, _ in R_SUB_ABLATIONS:
        w_sub, tbl_sub = tune_fusion_weights(
            sub_val[name], betas=weight_grid, gammas=(0.0,), eps_values=eps_grid, metric=metric
        )
        weights_map[name] = w_sub
        tuned_rows.append(
            {
                "project": project,
                "ranker": name,
                "alpha": w_sub.alpha,
                "beta": w_sub.beta,
                "gamma": w_sub.gamma,
                "eps": w_sub.eps,
                "val_apfdc": float(tbl_sub.iloc[0]["val_apfdc"]),
                "val_apfd": float(tbl_sub.iloc[0]["val_apfd"]),
                "boundary_flag": _boundary_flags(w_sub, weight_grid, eps_grid),
            }
        )

    kw = {"split": split, "split_by": split_by, "min_tests": min_tests}
    parts: list[pd.DataFrame] = [
        _replay_timed(RecentlyFailed(float(cfg["recently_failed_alpha"])), jobs, runs, **kw),
        _replay_timed(
            FusionRanker(
                name="p_only",
                weights=FusionWeights(alpha=1.0, beta=0.0, gamma=0.0, eps=default_eps),
                failure_model=FailureModel(**fm_cfg),
            ),
            jobs,
            runs,
            **kw,
        ),
        _replay_timed(
            FusionRanker(
                name="p_r",
                weights=weights_map["p_r"],
                failure_model=FailureModel(**fm_cfg),
                change_signal=TestChange(),
                change_context=change_context,
            ),
            jobs,
            runs,
            **kw,
        ),
        _replay_timed(
            FusionRanker(
                name="p_c",
                weights=weights_map["p_c"],
                failure_model=FailureModel(**fm_cfg),
                cost_signal=TestCost(),
                cost_stat=cost_stat,
            ),
            jobs,
            runs,
            **kw,
        ),
        _replay_timed(
            FusionRanker(
                name="p_r_c",
                weights=weights_map["p_r_c"],
                failure_model=FailureModel(**fm_cfg),
                change_signal=TestChange(),
                cost_signal=TestCost(),
                change_context=change_context,
                cost_stat=cost_stat,
            ),
            jobs,
            runs,
            **kw,
        ),
    ]

    for name, comps, use_naming in R_SUB_ABLATIONS:
        parts.append(
            _replay_timed(
                FusionRanker(
                    name=name,
                    weights=weights_map[name],
                    failure_model=FailureModel(**fm_cfg),
                    change_signal=TestChange(
                        components=comps,
                        use_naming_rules=use_naming,
                        naming_patterns=naming_patterns if use_naming else (),
                    ),
                    change_context=change_context,
                ),
                jobs,
                runs,
                **kw,
            )
        )

    opt_df = replay_optimal(jobs, runs, **kw)
    opt_df["latency_ms"] = np.nan
    parts.append(opt_df)

    per_job = pd.concat(parts, ignore_index=True).assign(project=project)
    return per_job, pd.DataFrame(tuned_rows)


def summarize_with_latency(per_job: pd.DataFrame) -> pd.DataFrame:
    """Summarize all metrics (including mean and p95 latency_ms) on failing and offenders subsets."""
    base = summarize(per_job, by=("project", "ranker"))
    p95_rows: list[dict[str, Any]] = []
    for subset, sub_df in (("failing", per_job), ("offenders", per_job[per_job["is_offender"].astype(bool)])):
        for (project, ranker), grp in sub_df.groupby(["project", "ranker"], sort=False):
            lat = grp["latency_ms"].dropna()
            p95 = float(np.percentile(lat, 95)) if len(lat) else np.nan
            p95_rows.append({"subset": subset, "project": project, "ranker": ranker, "p95_latency_ms": p95})
    p95_df = pd.DataFrame(p95_rows)
    out = base.merge(p95_df, on=["subset", "project", "ranker"], how="left")
    return out.rename(columns={"latency_ms": "mean_latency_ms"})


def build_comparisons(per_job: pd.DataFrame, projects: Sequence[str]) -> pd.DataFrame:
    """Paired Wilcoxon + A12 comparisons of fusion arms against p_only and recently_failed."""
    arms = ["p_r", "p_c", "p_r_c", *[name for name, _, _ in R_SUB_ABLATIONS]]
    baselines = ["p_only", "recently_failed"]
    metrics = ["apfd", "apfdc", "ttff_s"]
    rows: list[dict[str, Any]] = []

    for subset, sub_df in (("failing", per_job), ("offenders", per_job[per_job["is_offender"].astype(bool)])):
        for project in projects:
            proj_df = sub_df[sub_df["project"] == project]
            for metric in metrics:
                piv = proj_df.pivot(index="job_id", columns="ranker", values=metric)
                for arm in arms:
                    if arm not in piv.columns:
                        continue
                    for base in baselines:
                        if base not in piv.columns:
                            continue
                        res = compare(piv[arm], piv[base])
                        rows.append(
                            {
                                "subset": subset,
                                "project": project,
                                "metric": metric,
                                "ranker": arm,
                                "baseline": base,
                                **res,
                            }
                        )
    return pd.DataFrame(rows)


def check_e1_parity(per_job: pd.DataFrame, e1_csv: Path) -> pd.DataFrame:
    """Compare E2's `recently_failed` and `p_only` failing means against results/e1_baselines.csv."""
    if not e1_csv.exists():
        return pd.DataFrame()
    e1 = pd.read_csv(e1_csv)
    e1_fail = e1[(e1["subset"] == "failing") & (e1["ranker"].isin(["recently_failed", "p_only"]))]
    e2_fail = summarize_with_latency(per_job)
    e2_fail = e2_fail[
        (e2_fail["subset"] == "failing") & (e2_fail["ranker"].isin(["recently_failed", "p_only"]))
    ]
    merged = e2_fail.merge(
        e1_fail,
        on=["subset", "project", "ranker"],
        suffixes=("_e2", "_e1"),
        how="inner",
    )
    if merged.empty:
        return merged
    return pd.DataFrame(
        {
            "project": merged["project"],
            "ranker": merged["ranker"],
            "apfd_diff_pp": (merged["apfd_e2"] - merged["apfd_e1"]) * 100.0,
            "apfdc_diff_pp": (merged["apfdc_e2"] - merged["apfdc_e1"]) * 100.0,
            "ttff_diff_s": merged["ttff_s_e2"] - merged["ttff_s_e1"],
        }
    )


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).to_numpy():
        cells = ["" if pd.isna(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _format_summary_table(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ranker": table["ranker"],
            "jobs": table["jobs"].astype(int),
            "APFD %": (table["apfd"] * 100).round(2),
            "APFDc %": (table["apfdc"] * 100).round(2),
            "TTFF s": table["ttff_s"].round(1),
            "R@10%": (table["recall_at_10"] * 100).round(1),
            "R@25%": (table["recall_at_25"] * 100).round(1),
            "R@50%": (table["recall_at_50"] * 100).round(1),
            "mean ms": table["mean_latency_ms"].round(2),
            "p95 ms": table["p95_latency_ms"].round(2),
        }
    )


def render_markdown(
    summary: pd.DataFrame,
    tuned: pd.DataFrame,
    comps: pd.DataFrame,
    parity: pd.DataFrame,
    gate_projects: Sequence[str],
    split_by: str,
) -> str:
    lines = [
        "# E2: Signal Ablation (P, R, C)",
        "",
        "Generated by `experiments/e2_ablation.py` from `configs/experiments/e2.yaml`. "
        f"Split: **test** window (60/10/30 cuts in **{split_by}**); weights tuned strictly on "
        "**validation** (maximizing mean validation APFDc).",
        "",
        "## Tuned Validation Weights",
        "",
    ]
    tuned_fmt = tuned.copy()
    tuned_fmt["val_apfdc %"] = (tuned_fmt["val_apfdc"] * 100).round(2)
    tuned_fmt["val_apfd %"] = (tuned_fmt["val_apfd"] * 100).round(2)
    lines.append(
        _md_table(
            tuned_fmt[
                [
                    "project",
                    "ranker",
                    "alpha",
                    "beta",
                    "gamma",
                    "eps",
                    "val_apfdc %",
                    "val_apfd %",
                    "boundary_flag",
                ]
            ]
        )
    )
    lines.append("")

    if not parity.empty:
        lines += [
            "## E1 Parity Check (Test Split)",
            "",
            _md_table(parity.round(4)),
            "",
        ]

    failing = summary[summary["subset"] == "failing"]
    for project in failing["project"].drop_duplicates():
        proj_tbl = failing[failing["project"] == project]
        main_tbl = proj_tbl[proj_tbl["ranker"].isin(MAIN_RANKERS)]
        sub_tbl = proj_tbl[~proj_tbl["ranker"].isin(MAIN_RANKERS)]
        lines += [
            f"## {project} — Main Ablation (failing jobs)",
            "",
            _md_table(_format_summary_table(main_tbl)),
            "",
            f"## {project} — R Component Breakdown (failing jobs)",
            "",
            _md_table(_format_summary_table(sub_tbl)),
            "",
        ]

    gate_comps = comps[
        (comps["subset"] == "failing")
        & (comps["project"].isin(gate_projects))
        & (comps["ranker"].isin(["p_r", "p_c", "p_r_c"]))
        & (comps["metric"].isin(["apfd", "apfdc", "ttff_s"]))
    ].copy()
    if not gate_comps.empty:
        gate_comps["diff"] = np.where(
            gate_comps["metric"] == "ttff_s",
            gate_comps["mean_diff"].round(2),
            (gate_comps["mean_diff"] * 100).round(2),
        )
        gate_comps["p"] = gate_comps["p"].map(lambda x: f"{x:.2e}")
        gate_comps["a12"] = gate_comps.apply(lambda r: f"{r['a12']:.2f} ({r['magnitude']})", axis=1)
        lines += [
            "## Statistical Comparisons (Gate Projects, Failing Jobs)",
            "",
            _md_table(
                gate_comps[["project", "metric", "ranker", "baseline", "diff", "wins", "losses", "p", "a12"]]
            ),
            "",
        ]

    gate_status = "PASS" if set(gate_projects).issubset(set(failing["project"])) else "INCOMPLETE"
    lines += [
        "## Gate 3 Summary",
        "",
        f"E2 ablation completed across `{', '.join(gate_projects)}` (**Gate 3: {gate_status}** — "
        "ready for go/no-go decision on the E7 cost report). Offenders subset and all pairwise "
        "comparisons are saved in `results/e2_ablation.csv` and `results/e2_ablation_stats.csv`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/experiments/e2.yaml")
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/rtptorrent")
    ap.add_argument("--interim", type=Path, default=ROOT / "data/interim")
    ap.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    ap.add_argument("--out", type=Path, default=ROOT / "results/e2_ablation.md")
    ap.add_argument("--per-job", type=Path, default=ROOT / "data/interim/e2_per_job.parquet")
    ap.add_argument("--e1-csv", type=Path, default=ROOT / "results/e1_baselines.csv")
    ap.add_argument("--split-by", choices=["builds", "eligible"])
    ap.add_argument("--projects", nargs="*")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    split_by = args.split_by or cfg["split_by"]
    naming_patterns = load_naming_patterns(ROOT / cfg["naming_config"])
    projects = args.projects or cfg["projects"]

    per_job_parts: list[pd.DataFrame] = []
    tuned_parts: list[pd.DataFrame] = []
    for p in projects:
        t0 = time.time()
        jobs = pd.read_parquet(args.processed / p / "jobs.parquet")
        runs = pd.read_parquet(args.processed / p / "test_runs.parquet")
        ctx = load_change_context(repo_path(args.raw, p), jobs, runs, args.interim, p)
        pj, tw = run_project(p, jobs, runs, ctx, cfg, naming_patterns, split_by)
        per_job_parts.append(pj)
        tuned_parts.append(tw)
        print(f"{p}: {pj['job_id'].nunique()} test jobs scored [{time.time() - t0:.1f}s]", flush=True)

    per_job = pd.concat(per_job_parts, ignore_index=True)
    tuned = pd.concat(tuned_parts, ignore_index=True)
    summary = summarize_with_latency(per_job)
    comps = build_comparisons(per_job, projects)
    parity = check_e1_parity(per_job, args.e1_csv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    gate_projects = [p for p in cfg["gate_projects"] if p in projects] or projects
    args.out.write_text(render_markdown(summary, tuned, comps, parity, gate_projects, split_by))
    summary.assign(split_by=split_by).to_csv(args.out.with_suffix(".csv"), index=False, float_format="%.4f")
    comps.to_csv(args.out.parent / "e2_ablation_stats.csv", index=False, float_format="%.6g")
    tuned.to_csv(args.out.parent / "e2_tuned_weights.csv", index=False, float_format="%.6g")

    args.per_job.parent.mkdir(parents=True, exist_ok=True)
    per_job.assign(split_by=split_by).to_parquet(args.per_job, index=False)
    print(f"wrote {args.out}, e2_ablation.csv, e2_ablation_stats.csv, e2_tuned_weights.csv")


if __name__ == "__main__":
    main()
