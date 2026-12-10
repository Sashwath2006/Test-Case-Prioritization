"""Fusion engine (Phase 3): formula safety, P-only equivalence, ablations, and validation tuning."""

from __future__ import annotations

import numpy as np
import pytest

from synthetic import job, make_project, random_project
from tcp.core.eval.harness import replay
from tcp.core.fusion.engine import (
    DEFAULT_P_FLOOR,
    FusionRanker,
    FusionWeights,
    collect_validation_signals,
    fuse_scores,
    rank_by_score,
    tune_fusion_weights,
)
from tcp.core.models.failure_model import FailureModel
from tcp.core.schema import MIN_DURATION_S


def test_fuse_scores_exact_formula_and_breakdown_additivity():
    w = FusionWeights(alpha=1.0, beta=0.5, gamma=0.25, eps=1e-3)
    p = np.array([0.8, 0.2])
    r = np.array([0.5, 0.0])
    c = np.array([4.0, 2.0])

    bd = fuse_scores(p, r, c, w)
    expected_p = 1.0 * np.log(p)
    expected_r = 0.5 * np.log(1e-3 + r)
    expected_c = -0.25 * np.log(c)
    assert bd.p_term == pytest.approx(expected_p)
    assert bd.r_term == pytest.approx(expected_r)
    assert bd.c_term == pytest.approx(expected_c)
    assert bd.score == pytest.approx(expected_p + expected_r + expected_c)


def test_fuse_scores_nan_clipping_and_extreme_bounds_stay_finite():
    w = FusionWeights(alpha=1.0, beta=1.0, gamma=1.0, eps=1e-3)
    p = np.array([np.nan, 0.0, -0.5, 1.5, np.inf])
    r = np.array([np.nan, -1.0, 0.0, 2.0, np.inf])
    c = np.array([np.nan, -5.0, 0.0, 0.001, np.inf])

    bd = fuse_scores(p, r, c, w)
    assert np.all(np.isfinite(bd.score))
    assert np.all(np.isfinite(bd.p_term))
    assert np.all(np.isfinite(bd.r_term))
    assert np.all(np.isfinite(bd.c_term))
    assert bd.p[0] == pytest.approx(DEFAULT_P_FLOOR)
    assert bd.p[1] == pytest.approx(DEFAULT_P_FLOOR)
    assert bd.p[3] == pytest.approx(1.0)
    assert bd.r[0] == pytest.approx(0.0)
    assert bd.r[3] == pytest.approx(1.0)
    assert bd.c[0] == pytest.approx(1.0)
    assert bd.c[1] == pytest.approx(MIN_DURATION_S)
    assert bd.c[2] == pytest.approx(MIN_DURATION_S)


def test_fusion_weights_validation():
    with pytest.raises(ValueError):
        FusionWeights(alpha=-0.1)
    with pytest.raises(ValueError):
        FusionWeights(eps=0.0)
    with pytest.raises(ValueError):
        FusionWeights(beta=np.nan)


def test_rank_by_score_tie_breaking_is_deterministic_in_original_order():
    scores = np.array([1.0, 2.5, 2.5, 0.5, 2.5])
    assert rank_by_score(scores).tolist() == [1, 2, 4, 0, 3]


def test_p_only_fusion_matches_standalone_failure_model_cold_and_trained():
    """FusionRanker(alpha=1, beta=0, gamma=0) must produce identical orders to FailureModel
    both during cold-start (ewma_fast) and after XGBoost fits."""
    jobs, runs = random_project(seed=7, n_builds=24)
    fm_kwargs = {"retrain_every": 4, "min_failures": 5}
    standalone = FailureModel(**fm_kwargs)
    fused = FusionRanker(
        name="p_only_fused",
        weights=FusionWeights(alpha=1.0, beta=0.0, gamma=0.0),
        failure_model=FailureModel(**fm_kwargs),
    )

    jobs_sorted = jobs.sort_values(["build_seq", "job_id"]).reset_index(drop=True)
    runs_by_job = {int(jid): g.sort_values("orig_index") for jid, g in runs.groupby("job_id")}
    build_of = dict(zip(jobs_sorted["job_id"], jobs_sorted["build_seq"], strict=True))
    runs_by_build = {int(b): g for b, g in runs.groupby(runs["job_id"].map(build_of), sort=False)}

    saw_cold = False
    saw_trained = False
    for _, build_jobs in jobs_sorted.groupby("build_seq", sort=True):
        b_seq = int(build_jobs["build_seq"].iloc[0])
        for row in build_jobs.itertuples(index=False):
            tests = runs_by_job[int(row.job_id)][["test_id", "orig_index"]].reset_index(drop=True)
            job_dict = row._asdict()
            ord_standalone = standalone.order(job_dict, tests)
            ord_fused = fused.order(job_dict, tests)
            assert np.array_equal(ord_fused, ord_standalone)
            if standalone.model is None:
                saw_cold = True
            else:
                saw_trained = True
        b_runs = runs_by_build.get(b_seq, runs.iloc[:0])
        standalone.observe(build_jobs, b_runs)
        fused.observe(build_jobs, b_runs)

    assert saw_cold and saw_trained


def test_ablation_arms_p_c_and_p_r_c_improve_when_cost_and_relevance_discriminate():
    """Synthetic project where T0 and T1 always fail with equal history:
    - T1 is fast (0.5 s) and co-changed with src/Mod.java, T0 is slow (20.0 s) and unrelated.
    P+C and P+R+C must rank T1 ahead of T0, boosting APFDc over P-only."""
    builds_swapped = [
        [job(True, True, False, False, False, False, durations=[20.0, 0.5, 2.0, 2.0, 2.0, 2.0])]
        for _ in range(10)
    ]
    jobs, runs = make_project(builds_swapped)
    # In every build, src/Mod.java and T1 co-changed!
    jobs["changed_files"] = [["src/Mod.java", "T1"] for _ in range(len(jobs))]

    p_only = FusionRanker(
        name="p_only",
        weights=FusionWeights(alpha=1.0, beta=0.0, gamma=0.0),
        failure_model=FailureModel(retrain_every=2, min_failures=4),
    )
    p_c = FusionRanker(
        name="p_c",
        weights=FusionWeights(alpha=1.0, beta=0.0, gamma=1.0),
        failure_model=FailureModel(retrain_every=2, min_failures=4),
    )
    p_r_c = FusionRanker(
        name="p_r_c",
        weights=FusionWeights(alpha=1.0, beta=1.0, gamma=1.0),
        failure_model=FailureModel(retrain_every=2, min_failures=4),
    )

    res_p = replay(p_only, jobs, runs, split="test")
    res_pc = replay(p_c, jobs, runs, split="test")
    res_prc = replay(p_r_c, jobs, runs, split="test")
    assert res_pc["apfdc"].mean() >= res_p["apfdc"].mean()
    assert res_prc["apfdc"].mean() > res_p["apfdc"].mean()
    assert res_prc["ttff_s"].mean() < res_p["ttff_s"].mean()


def test_validation_only_tuning_collects_val_and_tunes_weights():
    builds = [
        [job(True, True, False, False, False, False, durations=[20.0, 0.5, 2.0, 2.0, 2.0, 2.0])]
        for _ in range(12)
    ]
    jobs, runs = make_project(builds)
    jobs["changed_files"] = [["src/Mod.java", "T1"] for _ in range(len(jobs))]

    records = collect_validation_signals(
        jobs,
        runs,
        failure_model=FailureModel(retrain_every=2, min_failures=4),
    )
    assert len(records) >= 1

    best_w, grid = tune_fusion_weights(
        records,
        betas=[0.0],
        gammas=[0.01, 0.5, 2.0],
        eps_values=[1e-3],
        metric="apfdc",
    )
    assert best_w.alpha == 1.0
    assert best_w.beta == 0.0
    assert best_w.gamma in (0.01, 0.5, 2.0)
    assert list(grid.columns) == ["alpha", "beta", "gamma", "eps", "val_apfdc", "val_apfd", "val_ttff_s"]
    assert grid["val_apfdc"].iloc[0] >= grid["val_apfdc"].iloc[-1]
