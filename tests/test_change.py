"""Change relevance R (Phase 3): unit tests for core signals and ingest Git/blob extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tcp.core.signals.change import (
    CHANGE_FEATURES,
    NAME_MATCH_FEATURE,
    TestChange,
    bm25_scores,
    change_features,
    tokenize,
    tokenize_path,
)
from tcp.ingest.change_context import load_change_context


def _job(job_id: int, build_seq: int, commit_sha: str, changed_files: list[str]) -> dict:
    return {
        "job_id": job_id,
        "build_seq": build_seq,
        "commit_sha": commit_sha,
        "changed_files": changed_files,
    }


def _runs(job_id: int, verdicts: dict[str, bool]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "job_id": job_id,
            "test_id": list(verdicts),
            "orig_index": range(len(verdicts)),
            "failed": list(verdicts.values()),
        }
    )


def test_tokenizer_splits_camel_case_snake_case_and_paths():
    assert tokenize("src/main/HttpCache_v2.java") == ["src", "main", "http", "cache", "v2", "java"]
    assert tokenize_path("src/test/java/com/foo/HttpCacheTest.java") == {
        "com",
        "foo",
        "http",
        "cache",
    }


def test_bm25_zero_overlap_and_empty_inputs_return_zeros():
    docs = [{"alpha": 2, "beta": 1}, {"gamma": 3}]
    assert bm25_scores(["unrelated", "token"], docs) == pytest.approx([0.0, 0.0])
    assert bm25_scores([], docs) == pytest.approx([0.0, 0.0])
    assert bm25_scores(["alpha"], [{}, {}]) == pytest.approx([0.0, 0.0])
    assert bm25_scores(["alpha"], []).size == 0

    scores = bm25_scores(["alpha", "beta"], docs)
    assert scores[0] == pytest.approx(1.0)
    assert scores[1] == pytest.approx(0.0)


def test_zero_prior_shrinkage_for_co_change_and_co_failure():
    tc = TestChange(co_change_k=2.0, co_failure_k=2.0)

    # Build 0: commit c0 edits F and test T1; T1 fails, T2 passes, T3 passes
    j0 = pd.DataFrame([_job(10, 0, "c0", ["src/F.java", "test/T1Test.java"])])
    r0 = _runs(10, {"T1": True, "T2": False, "T3": False})
    tc.observe(j0, r0)

    # Build 1: sibling jobs share commit c1 which edits F only; T1 fails in one sibling
    j1 = pd.DataFrame(
        [
            _job(20, 1, "c1", ["src/F.java"]),
            _job(21, 1, "c1", ["src/F.java"]),
        ]
    )
    r1 = pd.concat([_runs(20, {"T1": True, "T2": False}), _runs(21, {"T1": False, "T2": False})])
    tc.observe(j1, r1)

    # Build 2 queries src/F.java:
    # c(F) = 2 unique commits (c0, c1 -> sibling jobs NOT double counted!)
    # c(F, test/T1Test.java) = 1 -> 1 / (2 + 2) = 0.25
    # c(F, test/T2Test.java) = 0 -> 0.0 (zero-prior, NOT > 0!)
    # co_failure(F, T1): 2 fails in 3 runs -> 2 / (3 + 2) = 0.40
    # co_failure(F, T2): 0 fails in 3 runs -> 0.0
    job2 = _job(30, 2, "c2", ["src/F.java"])
    paths = {"T1": "test/T1Test.java", "T2": "test/T2Test.java", "T3": "test/T3Test.java"}
    feats = tc.features(job2, ["T1", "T2", "T3"], test_paths=paths)
    by_test = {
        tid: dict(zip(CHANGE_FEATURES, feats[i], strict=True)) for i, tid in enumerate(["T1", "T2", "T3"])
    }
    assert by_test["T1"]["co_change"] == pytest.approx(0.25)
    assert by_test["T2"]["co_change"] == pytest.approx(0.0)
    assert by_test["T1"]["co_failure"] == pytest.approx(0.40)
    assert by_test["T2"]["co_failure"] == pytest.approx(0.0)
    assert by_test["T3"]["co_failure"] == pytest.approx(0.0)


def test_direct_test_file_edit_gives_unit_co_change():
    tc = TestChange()
    job0 = _job(1, 0, "c0", ["test/T1Test.java"])
    feats = tc.features(job0, ["T1", "T2"], test_paths={"T1": "test/T1Test.java", "T2": "test/T2Test.java"})
    assert feats[0, CHANGE_FEATURES.index("co_change")] == pytest.approx(1.0)
    assert feats[1, CHANGE_FEATURES.index("co_change")] == pytest.approx(0.0)


def test_naming_rules_off_by_default_and_toggleable():
    job0 = _job(1, 0, "c0", ["src/main/java/com/foo/Cache.java"])
    tc_default = TestChange()
    assert tc_default.feature_names == CHANGE_FEATURES
    assert NAME_MATCH_FEATURE not in tc_default.feature_names

    tc_named = TestChange(
        use_naming_rules=True,
        naming_patterns=[r"^(?P<src>.+)Test$"],
    )
    assert tc_named.feature_names == (*CHANGE_FEATURES, NAME_MATCH_FEATURE)
    feats = tc_named.features(
        job0,
        ["com.foo.CacheTest", "com.foo.OtherTest"],
        test_paths={
            "com.foo.CacheTest": "src/test/java/com/foo/CacheTest.java",
            "com.foo.OtherTest": "src/test/java/com/foo/OtherTest.java",
        },
    )
    idx = tc_named.feature_names.index(NAME_MATCH_FEATURE)
    assert feats[0, idx] == pytest.approx(1.0)
    assert feats[1, idx] == pytest.approx(0.0)


def test_score_supports_component_ablation():
    tc = TestChange()
    job0 = _job(1, 0, "c0", ["src/Cache.java"])
    texts = {
        "T_match": "public class CacheTest { void testEvictCache() { cachePut(); } }",
        "T_other": "public class NetworkTest { void testSocket() { connect(); } }",
    }
    s_bm25 = tc.score(
        job0,
        ["T_match", "T_other"],
        diff_tokens=["cache", "evict"],
        test_texts=texts,
        components=("bm25_sim",),
    )
    assert s_bm25[0] == pytest.approx(1.0)
    assert s_bm25[1] == pytest.approx(0.0)

    s_all = tc.score(job0, ["T_match", "T_other"], diff_tokens=["cache", "evict"], test_texts=texts)
    assert 0.0 < s_all[0] <= 1.0
    assert s_all[0] > s_all[1]


def test_builds_must_come_in_order():
    tc = TestChange()
    tc.observe(pd.DataFrame([_job(1, 2, "c2", ["a.py"])]), _runs(1, {"T1": False}))
    with pytest.raises(ValueError):
        tc.features(_job(2, 2, "c2b", ["a.py"]), ["T1"])
    with pytest.raises(ValueError):
        tc.observe(pd.DataFrame([_job(3, 1, "c1", ["a.py"])]), _runs(3, {"T1": False}))


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def _commit(repo: Path, msg: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", msg)
    return _git(repo, "rev-parse", "HEAD")


def test_ingest_change_context_reads_point_in_time_blobs_without_future_leakage(tmp_path):
    """Test source text at commit c0 must NOT contain tokens added to that test file in future commit c1."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "src" / "main" / "java" / "com" / "demo").mkdir(parents=True)
    (repo / "src" / "test" / "java" / "com" / "demo").mkdir(parents=True)

    (repo / "src" / "main" / "java" / "com" / "demo" / "Widget.java").write_text(
        "class Widget { int alpha; }"
    )
    (repo / "src" / "test" / "java" / "com" / "demo" / "WidgetTest.java").write_text(
        "class WidgetTest { void testAlpha() {} }"
    )
    c0 = _commit(repo, "initial widget")

    (repo / "src" / "main" / "java" / "com" / "demo" / "Widget.java").write_text(
        "class Widget { int alpha; int futureZetaToken; }"
    )
    (repo / "src" / "test" / "java" / "com" / "demo" / "WidgetTest.java").write_text(
        "class WidgetTest { void testAlpha() {} void testFutureZetaToken() {} }"
    )
    c1 = _commit(repo, "add zeta in future")

    jobs = pd.DataFrame(
        [
            {
                "job_id": 100,
                "build_seq": 0,
                "commit_sha": c0,
                "parent_sha": None,
                "changed_files": ["src/main/java/com/demo/Widget.java"],
            },
            {
                "job_id": 101,
                "build_seq": 1,
                "commit_sha": c1,
                "parent_sha": c0,
                "changed_files": [
                    "src/main/java/com/demo/Widget.java",
                    "src/test/java/com/demo/WidgetTest.java",
                ],
            },
        ]
    )
    runs = pd.concat(
        [
            _runs(100, {"com.demo.WidgetTest": False}),
            _runs(101, {"com.demo.WidgetTest": True}),
        ],
        ignore_index=True,
    )
    ctx = load_change_context(repo, jobs, runs, tmp_path / "interim", "demo")

    c0_counts = ctx.test_token_counts(c0)["com.demo.WidgetTest"]
    c1_counts = ctx.test_token_counts(c1)["com.demo.WidgetTest"]
    assert "alpha" in c0_counts
    assert "future" not in c0_counts and "zeta" not in c0_counts
    assert "future" in c1_counts and "zeta" in c1_counts
    assert "zeta" in ctx.diff_tokens(c1)

    feats = change_features(
        jobs,
        runs,
        diff_tokens_by_commit={c0: ctx.diff_tokens(c0), c1: ctx.diff_tokens(c1)},
        test_paths_by_commit={c0: ctx.test_paths(c0), c1: ctx.test_paths(c1)},
        test_token_counts_by_commit={c0: ctx.test_token_counts(c0), c1: ctx.test_token_counts(c1)},
    )
    assert feats.shape == (2, 2 + len(CHANGE_FEATURES))
    assert np.all(np.isfinite(feats[list(CHANGE_FEATURES)].to_numpy()))

    # Missing commit SHA (e.g. deleted PR commit in RTPTorrent) falls back cleanly to path tokens
    missing_sha = "0" * 40
    jobs_missing = pd.DataFrame(
        [
            {
                "job_id": 102,
                "build_seq": 2,
                "commit_sha": missing_sha,
                "parent_sha": None,
                "changed_files": ["src/main/java/com/demo/Widget.java"],
            }
        ]
    )
    runs_missing = _runs(102, {"com.demo.WidgetTest": False})
    ctx_missing = load_change_context(repo, jobs_missing, runs_missing, tmp_path / "interim2", "demo2")
    assert "widget" in ctx_missing.diff_tokens(missing_sha)
    assert ctx_missing.test_token_counts(missing_sha) == {}
