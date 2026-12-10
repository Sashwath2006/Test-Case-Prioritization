"""One-line explanations per ranked test (Phase 4): drivers from P, R, and C.

Pure `tcp.core` module (no `ingest` or `integrations` imports). Uses `FusionBreakdown`,
`TestChange` component scores, and `TestHistory` cold-start flags to produce concise,
machine- and human-readable explanations for each ranked test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from tcp.core.fusion.engine import FusionBreakdown, FusionRanker, rank_by_score
from tcp.core.signals.history import HISTORY_FEATURES

_R_DRIVER_LABELS: dict[str, str] = {
    "co_change": "co-changed",
    "bm25_sim": "diff match BM25",
    "co_failure": "co-failed",
    "path_sim": "path overlap",
    "name_match": "name match",
}


@dataclass(frozen=True, slots=True)
class RankedTest:
    """One ranked test with raw signals, weighted log-terms, and a one-line explanation."""

    rank: int
    test_id: str
    score: float
    p: float
    r: float
    c: float
    p_term: float
    r_term: float
    c_term: float
    r_components: dict[str, float]
    is_new: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "test_id": self.test_id,
            "score": round(self.score, 4),
            "p": round(self.p, 6),
            "r": round(self.r, 6),
            "c": round(self.c, 4),
            "p_term": round(self.p_term, 4),
            "r_term": round(self.r_term, 4),
            "c_term": round(self.c_term, 4),
            "r_components": {k: round(v, 4) for k, v in self.r_components.items()},
            "is_new": self.is_new,
            "reason": self.reason,
        }


def format_duration(seconds: float) -> str:
    """Concise human-readable duration in seconds."""
    if seconds < 1.0:
        return f"{seconds:.2f} s"
    return f"{seconds:.1f} s"


def format_fail_risk(p: float, *, is_new: bool = False) -> str:
    """Format failure probability as a concise percentage string."""
    pct = p * 100.0
    if pct >= 10.0:
        risk = f"{pct:.0f}% fail risk"
    elif pct >= 0.1:
        risk = f"{pct:.1f}% fail risk"
    else:
        risk = "<0.1% fail risk"
    return f"{risk} (new)" if is_new else risk


def format_r_driver(r: float, r_components: Mapping[str, float]) -> str:
    """Describe the strongest active relevance driver, or 'no change link' when R == 0."""
    if r <= 0.0 or not r_components:
        return "no change link"
    best_name, best_val = max(r_components.items(), key=lambda kv: kv[1])
    if best_val <= 0.0:
        return "no change link"
    if best_name == "co_change" and best_val >= 1.0 - 1e-9:
        return "test file changed"
    if best_name == "name_match" and best_val >= 1.0 - 1e-9:
        return "name match"
    label = _R_DRIVER_LABELS.get(best_name, best_name)
    return f"{label} ({best_val:.2f})"


def format_reason(
    p: float,
    r: float,
    c: float,
    r_components: Mapping[str, float],
    *,
    is_new: bool = False,
) -> str:
    """Build a concise one-line explanation for one ranked test."""
    parts = [
        format_fail_risk(p, is_new=is_new),
        format_r_driver(r, r_components),
        format_duration(c),
    ]
    return ", ".join(parts)


def build_explanations(
    test_ids: Sequence[str],
    breakdown: FusionBreakdown,
    r_matrix: np.ndarray,
    r_feature_names: Sequence[str],
    *,
    is_new_flags: Sequence[bool] | None = None,
) -> list[RankedTest]:
    """Assemble ranked `RankedTest` records from precomputed fusion and R breakdowns."""
    n = len(test_ids)
    if r_matrix.shape != (n, len(r_feature_names)):
        raise ValueError(f"r_matrix shape {r_matrix.shape} does not match ({n}, {len(r_feature_names)})")
    if is_new_flags is not None and len(is_new_flags) != n:
        raise ValueError(f"expected {n} is_new_flags, got {len(is_new_flags)}")

    order = rank_by_score(breakdown.score)
    results: list[RankedTest] = []
    for rank_idx, pos in enumerate(order, start=1):
        i = int(pos)
        r_comps = {name: float(r_matrix[i, j]) for j, name in enumerate(r_feature_names)}
        p_val = float(breakdown.p[i])
        r_val = float(breakdown.r[i])
        c_val = float(breakdown.c[i])
        new_flag = bool(is_new_flags[i]) if is_new_flags is not None else False
        reason = format_reason(p_val, r_val, c_val, r_comps, is_new=new_flag)
        results.append(
            RankedTest(
                rank=rank_idx,
                test_id=str(test_ids[i]),
                score=float(breakdown.score[i]),
                p=p_val,
                r=r_val,
                c=c_val,
                p_term=float(breakdown.p_term[i]),
                r_term=float(breakdown.r_term[i]),
                c_term=float(breakdown.c_term[i]),
                r_components=r_comps,
                is_new=new_flag,
                reason=reason,
            )
        )
    return results


def explain_job(
    job: Mapping[str, Any],
    tests: pd.DataFrame,
    ranker: FusionRanker,
) -> list[RankedTest]:
    """Score `tests` for `job` using `ranker` and return ranked tests with explanations."""
    test_ids = tests["test_id"].tolist()
    build_seq = int(job["build_seq"])
    breakdown = ranker.score_details(job, tests)

    sha = str(job["commit_sha"])
    ctx = ranker.change_context
    r_matrix = ranker.change_signal.features(
        job,
        test_ids,
        diff_tokens=ctx.diff_tokens(sha) if ctx is not None else None,
        test_paths=ctx.test_paths(sha) if ctx is not None else None,
        test_token_counts=ctx.test_token_counts(sha) if ctx is not None else None,
    )
    is_new_col = HISTORY_FEATURES.index("is_new")
    hist_matrix = ranker.failure_model.history.features(test_ids, build_seq)
    is_new_flags = [bool(v) for v in hist_matrix[:, is_new_col]]

    return build_explanations(
        test_ids,
        breakdown,
        r_matrix,
        ranker.change_signal.feature_names,
        is_new_flags=is_new_flags,
    )
