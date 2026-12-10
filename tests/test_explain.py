"""Unit tests for per-test explanations (Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tcp.core.explain.explain import (
    build_explanations,
    explain_job,
    format_fail_risk,
    format_r_driver,
)
from tcp.core.fusion.engine import FusionBreakdown, FusionRanker, FusionWeights, fuse_scores
from tcp.core.models.failure_model import FailureModel
from tcp.core.signals.change import CHANGE_FEATURES


def test_format_helpers_cover_risk_cold_start_and_drivers():
    assert format_fail_risk(0.623) == "62% fail risk"
    assert format_fail_risk(0.034) == "3.4% fail risk"
    assert format_fail_risk(0.0002, is_new=True) == "<0.1% fail risk (new)"

    assert format_r_driver(1.0, {"co_change": 1.0, "bm25_sim": 0.2}) == "test file changed"
    assert format_r_driver(0.5, {"co_change": 0.4, "bm25_sim": 0.85}) == "diff match BM25 (0.85)"
    assert format_r_driver(0.0, {"co_change": 0.0, "bm25_sim": 0.0}) == "no change link"


def test_build_explanations_orders_descending_and_preserves_terms():
    w = FusionWeights(alpha=1.0, beta=0.5, gamma=0.25, eps=1e-3)
    bd: FusionBreakdown = fuse_scores([0.1, 0.7], [0.0, 0.5], [10.0, 2.0], w)
    r_mat = np.array([[0.0, 0.0, 0.0, 0.0], [0.5, 0.9, 0.0, 0.1]])

    ranked = build_explanations(
        ["T_slow", "T_fast"],
        bd,
        r_mat,
        CHANGE_FEATURES,
        is_new_flags=[True, False],
    )
    assert [t.rank for t in ranked] == [1, 2]
    assert [t.test_id for t in ranked] == ["T_fast", "T_slow"]
    assert ranked[0].is_new is False
    assert "70% fail risk" in ranked[0].reason
    assert "diff match BM25 (0.90)" in ranked[0].reason
    assert "2.0 s" in ranked[0].reason
    assert ranked[1].is_new is True
    assert "10% fail risk (new)" in ranked[1].reason
    assert "no change link" in ranked[1].reason


def test_explain_job_integrates_with_fusion_ranker():
    ranker = FusionRanker(
        name="p_r_c",
        weights=FusionWeights(alpha=1.0, beta=1.0, gamma=0.5, eps=1e-3),
        failure_model=FailureModel(retrain_every=2, min_failures=2),
    )
    j0 = pd.DataFrame(
        [
            {
                "job_id": 100,
                "build_seq": 0,
                "commit_sha": "c0",
                "changed_files": ["src/A.java", "test/ATest.java"],
            }
        ]
    )
    r0 = pd.DataFrame(
        {
            "job_id": [100, 100],
            "test_id": ["test/ATest.java", "test/BTest.java"],
            "orig_index": [0, 1],
            "failed": [True, False],
            "duration_s": [1.0, 8.0],
        }
    )
    ranker.observe(j0, r0)

    job1 = {
        "job_id": 101,
        "build_seq": 1,
        "commit_sha": "c1",
        "changed_files": ["src/A.java"],
    }
    tests1 = pd.DataFrame({"test_id": ["test/BTest.java", "test/ATest.java"], "orig_index": [0, 1]})
    ranked = explain_job(job1, tests1, ranker)
    assert ranked[0].test_id == "test/ATest.java"
    assert "co-changed" in ranked[0].reason or "co-failed" in ranked[0].reason
    assert ranked[0].to_dict()["rank"] == 1
