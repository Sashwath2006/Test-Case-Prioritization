"""Change relevance R (Phase 3): language-neutral signals linking a commit's change to each test.

Components (all in [0, 1], combined via mean of active components):
  co_change   how often the test file and the changed files were edited in the same past commits
              (incremental over builds < b, deduplicated per commit_sha, zero-prior shrinkage)
  bm25_sim    Okapi BM25 similarity between the current commit's diff tokens and each test's source
              tokens at that commit (0.0 when diff and tests have zero token overlap)
  co_failure  how often the test failed in past builds (< b) touching the same changed files
              (zero-prior shrinkage: fails(f, t) / (runs(f, t) + k), 0.0 when fails == 0)
  path_sim    token Jaccard overlap between changed file paths and the test path/id (day-0 fallback)

Optional extra (off by default):
  name_match  regex-based test-to-source name match (e.g. configs/naming/java.yaml), enabled only
              when `use_naming_rules=True` and `naming_patterns` are provided.

The temporal rule (AGENTS.md): `co_change` and `co_failure` for a job in build `b` use only builds
with `build_seq < b`, never its sibling jobs. `TestChange` is the single implementation for both
offline tables (`change_features`) and live scoring.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

CHANGE_FEATURES: tuple[str, ...] = (
    "co_change",
    "bm25_sim",
    "co_failure",
    "path_sim",
)
NAME_MATCH_FEATURE = "name_match"

DEFAULT_SHRINKAGE_K = 2.0
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_MAX_COCHANGE_FILES = 100

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TOKEN_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+")
_GENERIC_PATH_TOKENS = frozenset({"src", "main", "test", "tests", "java", "py", "js", "ts"})


def tokenize(text: str) -> list[str]:
    """Language-neutral identifier and text tokenizer (CamelCase + snake_case + punctuation)."""
    if not text:
        return []
    tokens: list[str] = []
    for chunk in _TOKEN_SPLIT_RE.split(text):
        if not chunk:
            continue
        for part in _CAMEL_RE.split(chunk):
            low = part.lower()
            if len(low) >= 2:
                tokens.append(low)
    return tokens


def tokenize_path(path: str) -> set[str]:
    """Tokenize a file path or dotted test id, dropping generic directory/extension tokens."""
    return {tok for tok in tokenize(path) if tok not in _GENERIC_PATH_TOKENS}


def bm25_scores(
    query_tokens: Sequence[str] | Mapping[str, int],
    doc_token_counts: Sequence[Mapping[str, int]],
    *,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> np.ndarray:
    """Normalized Okapi BM25 similarity in [0, 1] across candidate documents.

    Returns all zeros when `query_tokens` is empty, all documents are empty, or there is zero
    token overlap between the query and every document (no division by zero or NaN).
    """
    n_docs = len(doc_token_counts)
    if n_docs == 0 or not query_tokens:
        return np.zeros(n_docs, dtype=float)

    q_counts: Mapping[str, int] = query_tokens if isinstance(query_tokens, Mapping) else Counter(query_tokens)
    if not q_counts:
        return np.zeros(n_docs, dtype=float)

    doc_lens = np.array([sum(d.values()) for d in doc_token_counts], dtype=float)
    avgdl = float(doc_lens.mean())
    if avgdl <= 0.0:
        return np.zeros(n_docs, dtype=float)

    query_terms = [term for term in q_counts if any(term in d for d in doc_token_counts)]
    if not query_terms:
        return np.zeros(n_docs, dtype=float)

    scores = np.zeros(n_docs, dtype=float)
    for term in query_terms:
        df = sum(1 for d in doc_token_counts if d.get(term, 0) > 0)
        idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        q_weight = float(q_counts[term])
        for i, d in enumerate(doc_token_counts):
            tf = d.get(term, 0)
            if tf <= 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (doc_lens[i] / avgdl))
            scores[i] += q_weight * idf * (tf * (k1 + 1.0)) / denom

    max_score = float(scores.max())
    if max_score <= 0.0 or not math.isfinite(max_score):
        return np.zeros(n_docs, dtype=float)
    return scores / max_score


def _extract_source_stem(
    test_id: str,
    test_path: str | None,
    compiled_patterns: Sequence[re.Pattern[str]],
) -> str | None:
    """Extract the target source class stem from a test path/id using configured regex rules."""
    if test_path:
        stem = test_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    else:
        stem = test_id.rsplit(".", 1)[-1].split("$", 1)[0]
    for pat in compiled_patterns:
        m = pat.match(stem)
        if m and "src" in m.groupdict():
            return m.group("src")
    return None


@dataclass(slots=True)
class _CoFailureStats:
    runs: int = 0
    fails: int = 0


class TestChange:
    """Incremental change-relevance state. Call `features`/`score` for a build, then `observe` it."""

    __test__ = False
    name = "change"

    def __init__(
        self,
        *,
        co_change_k: float = DEFAULT_SHRINKAGE_K,
        co_failure_k: float = DEFAULT_SHRINKAGE_K,
        bm25_k1: float = DEFAULT_BM25_K1,
        bm25_b: float = DEFAULT_BM25_B,
        max_cochange_files: int = DEFAULT_MAX_COCHANGE_FILES,
        components: Sequence[str] = CHANGE_FEATURES,
        use_naming_rules: bool = False,
        naming_patterns: Sequence[str] = (),
    ) -> None:
        if co_change_k <= 0 or co_failure_k <= 0:
            raise ValueError("shrinkage constants must be positive")
        if max_cochange_files < 1:
            raise ValueError("max_cochange_files must be at least 1")
        valid_components = set(CHANGE_FEATURES) | {NAME_MATCH_FEATURE}
        unknown = [c for c in components if c not in valid_components]
        if unknown:
            raise ValueError(f"unknown change components: {unknown}")

        self.co_change_k = float(co_change_k)
        self.co_failure_k = float(co_failure_k)
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.max_cochange_files = int(max_cochange_files)
        self.use_naming_rules = bool(use_naming_rules)
        self._patterns = [re.compile(p) for p in naming_patterns]
        if self.use_naming_rules and NAME_MATCH_FEATURE not in components:
            self.components = (*components, NAME_MATCH_FEATURE)
        else:
            self.components = tuple(components)

        self._last_observed = -1
        self._seen_commits: set[str] = set()
        self._next_commit_id = 0
        self._file_commits: dict[str, set[int]] = {}
        self._co_failures: dict[str, dict[str, _CoFailureStats]] = {}

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.use_naming_rules:
            return (*CHANGE_FEATURES, NAME_MATCH_FEATURE)
        return CHANGE_FEATURES

    def _co_change_scores(
        self,
        changed_files: Sequence[str],
        test_ids: Sequence[str],
        test_paths: Mapping[str, str] | None,
    ) -> np.ndarray:
        n = len(test_ids)
        out = np.zeros(n, dtype=float)
        if not changed_files or n == 0:
            return out
        changed_set = set(changed_files)
        changed_cids = [(f, cids) for f in changed_set if (cids := self._file_commits.get(f))]
        k = self.co_change_k
        for i, tid in enumerate(test_ids):
            t_path = test_paths.get(tid, tid) if test_paths is not None else tid
            if t_path in changed_set:
                out[i] = 1.0
                continue
            t_cids = self._file_commits.get(t_path)
            if not t_cids or not changed_cids:
                continue
            best = 0.0
            for _, f_cids in changed_cids:
                overlap = len(f_cids & t_cids)
                if overlap > 0:
                    val = overlap / (len(f_cids) + k)
                    if val > best:
                        best = val
            out[i] = best
        return out

    def _co_failure_scores(self, changed_files: Sequence[str], test_ids: Sequence[str]) -> np.ndarray:
        n = len(test_ids)
        out = np.zeros(n, dtype=float)
        if not changed_files or n == 0:
            return out
        file_maps = [f_map for f in dict.fromkeys(changed_files) if (f_map := self._co_failures.get(f))]
        if not file_maps:
            return out
        k = self.co_failure_k
        for i, tid in enumerate(test_ids):
            best = 0.0
            for f_map in file_maps:
                stats = f_map.get(tid)
                if stats is not None and stats.fails > 0:
                    val = stats.fails / (stats.runs + k)
                    if val > best:
                        best = val
            out[i] = best
        return out

    @staticmethod
    def _path_sim_scores(
        changed_files: Sequence[str],
        test_ids: Sequence[str],
        test_paths: Mapping[str, str] | None,
    ) -> np.ndarray:
        n = len(test_ids)
        out = np.zeros(n, dtype=float)
        if not changed_files or n == 0:
            return out
        changed_tokens = [toks for f in dict.fromkeys(changed_files) if (toks := tokenize_path(f))]
        if not changed_tokens:
            return out
        for i, tid in enumerate(test_ids):
            t_target = test_paths.get(tid, tid) if test_paths is not None else tid
            t_toks = tokenize_path(t_target)
            if not t_toks:
                continue
            best = 0.0
            for f_toks in changed_tokens:
                inter = len(f_toks & t_toks)
                if inter > 0:
                    jaccard = inter / len(f_toks | t_toks)
                    if jaccard > best:
                        best = jaccard
            out[i] = best
        return out

    def _name_match_scores(
        self,
        changed_files: Sequence[str],
        test_ids: Sequence[str],
        test_paths: Mapping[str, str] | None,
    ) -> np.ndarray:
        n = len(test_ids)
        out = np.zeros(n, dtype=float)
        if not changed_files or n == 0 or not self._patterns:
            return out
        changed_stems = {f.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower() for f in changed_files}
        for i, tid in enumerate(test_ids):
            t_path = test_paths.get(tid) if test_paths is not None else None
            src = _extract_source_stem(tid, t_path, self._patterns)
            if src is not None and src.lower() in changed_stems:
                out[i] = 1.0
        return out

    def features(
        self,
        job: Mapping[str, Any],
        test_ids: Sequence[str],
        *,
        diff_tokens: Sequence[str] | Mapping[str, int] | None = None,
        test_paths: Mapping[str, str] | None = None,
        test_token_counts: Mapping[str, Mapping[str, int]] | None = None,
        test_texts: Mapping[str, str] | None = None,
    ) -> np.ndarray:
        """Feature matrix (len(test_ids) x len(feature_names)) for tests about to run in `job`."""
        build_seq = int(job["build_seq"])
        if build_seq <= self._last_observed:
            raise ValueError(f"build {build_seq} already observed: its features would see its own results")

        n = len(test_ids)
        names = self.feature_names
        if n == 0:
            return np.empty((0, len(names)), dtype=float)

        changed_raw = job.get("changed_files", ())
        changed_files = [str(f) for f in changed_raw] if changed_raw is not None else []

        co_change = self._co_change_scores(changed_files, test_ids, test_paths)
        co_failure = self._co_failure_scores(changed_files, test_ids)
        path_sim = self._path_sim_scores(changed_files, test_ids, test_paths)

        if diff_tokens is not None and (test_token_counts is not None or test_texts is not None):
            if test_token_counts is not None:
                docs = [test_token_counts.get(tid, {}) for tid in test_ids]
            else:
                assert test_texts is not None
                docs = [Counter(tokenize(test_texts.get(tid, ""))) for tid in test_ids]
            bm25 = bm25_scores(diff_tokens, docs, k1=self.bm25_k1, b=self.bm25_b)
        else:
            bm25 = np.zeros(n, dtype=float)

        cols = [co_change, bm25, co_failure, path_sim]
        if self.use_naming_rules:
            cols.append(self._name_match_scores(changed_files, test_ids, test_paths))
        return np.column_stack(cols)

    def score(
        self,
        job: Mapping[str, Any],
        test_ids: Sequence[str],
        *,
        diff_tokens: Sequence[str] | Mapping[str, int] | None = None,
        test_paths: Mapping[str, str] | None = None,
        test_token_counts: Mapping[str, Mapping[str, int]] | None = None,
        test_texts: Mapping[str, str] | None = None,
        components: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Scalar change relevance R(t) in [0, 1] as the mean of active components."""
        mat = self.features(
            job,
            test_ids,
            diff_tokens=diff_tokens,
            test_paths=test_paths,
            test_token_counts=test_token_counts,
            test_texts=test_texts,
        )
        if mat.shape[0] == 0:
            return np.zeros(0, dtype=float)
        active = tuple(components) if components is not None else self.components
        if not active:
            return np.zeros(mat.shape[0], dtype=float)
        names = self.feature_names
        indices = [names.index(c) for c in active]
        return mat[:, indices].mean(axis=1)

    def observe(self, jobs: pd.DataFrame, runs: pd.DataFrame) -> None:
        """Update co-change and co-failure state after one finished build, in build_seq order."""
        if len(jobs) == 0:
            return
        build_seq = int(jobs["build_seq"].iloc[0])
        if build_seq <= self._last_observed:
            raise ValueError(f"builds must be observed in order: {build_seq} after {self._last_observed}")
        if (jobs["build_seq"] != build_seq).any():
            raise ValueError("observe expects jobs of a single build_seq")
        self._last_observed = build_seq

        changed_by_job: dict[int, list[str]] = {}
        for row in jobs.itertuples(index=False):
            jid = int(row.job_id)
            sha = str(row.commit_sha)
            raw_files = row.changed_files
            files = list(dict.fromkeys(str(f) for f in raw_files)) if raw_files is not None else []
            changed_by_job[jid] = files

            # Co-change: record each unique commit_sha once (sibling jobs share commits)
            if sha not in self._seen_commits:
                self._seen_commits.add(sha)
                if 0 < len(files) <= self.max_cochange_files:
                    cid = self._next_commit_id
                    self._next_commit_id += 1
                    for f in files:
                        bucket = self._file_commits.get(f)
                        if bucket is None:
                            bucket = self._file_commits[f] = set()
                        bucket.add(cid)

        if len(runs) == 0:
            return

        run_order = np.lexsort((runs["orig_index"].to_numpy(), runs["job_id"].to_numpy()))
        job_ids = runs["job_id"].to_numpy(dtype=np.int64)[run_order]
        test_ids = runs["test_id"].to_numpy()[run_order]
        failed = runs["failed"].to_numpy(dtype=bool)[run_order]

        for jid, tid, f_bool in zip(job_ids, test_ids, failed, strict=True):
            files = changed_by_job.get(int(jid), ())
            if not files or len(files) > self.max_cochange_files:
                continue
            for f in files:
                f_map = self._co_failures.get(f)
                if f_map is None:
                    f_map = self._co_failures[f] = {}
                stats = f_map.get(tid)
                if stats is None:
                    stats = f_map[tid] = _CoFailureStats()
                stats.runs += 1
                if f_bool:
                    stats.fails += 1


def change_features(
    jobs: pd.DataFrame,
    runs: pd.DataFrame,
    *,
    diff_tokens_by_commit: Mapping[str, Sequence[str] | Mapping[str, int]] | None = None,
    test_paths_by_commit: Mapping[str, Mapping[str, str]] | None = None,
    test_token_counts_by_commit: Mapping[str, Mapping[str, Mapping[str, int]]] | None = None,
    change: TestChange | None = None,
) -> pd.DataFrame:
    """CHANGE_FEATURES for every run in `runs` (same index), computed strictly from builds < b."""
    jobs_sorted = jobs.sort_values(["build_seq", "job_id"])
    job_map = {int(r["job_id"]): r for r in jobs_sorted.to_dict("records")}
    build_of = dict(zip(jobs["job_id"], jobs["build_seq"], strict=True))
    build = runs["job_id"].map(build_of)
    if build.isna().any():
        raise ValueError("runs contain jobs that are not in `jobs`")

    tracker = change if change is not None else TestChange()
    cols = list(tracker.feature_names)
    blocks: list[pd.DataFrame] = []
    runs_by_job = {int(jid): grp for jid, grp in runs.groupby("job_id", sort=False)}
    empty_runs = runs.iloc[:0]

    for _build_seq, build_jobs in jobs_sorted.groupby("build_seq", sort=True):
        b_runs_parts: list[pd.DataFrame] = []
        for jid in build_jobs["job_id"]:
            j_runs = runs_by_job.get(int(jid))
            if j_runs is None or len(j_runs) == 0:
                continue
            b_runs_parts.append(j_runs)
            job = job_map[int(jid)]
            sha = str(job["commit_sha"])
            values = tracker.features(
                job,
                j_runs["test_id"].tolist(),
                diff_tokens=diff_tokens_by_commit.get(sha) if diff_tokens_by_commit else None,
                test_paths=test_paths_by_commit.get(sha) if test_paths_by_commit else None,
                test_token_counts=(
                    test_token_counts_by_commit.get(sha) if test_token_counts_by_commit else None
                ),
            )
            blocks.append(pd.DataFrame(values, index=j_runs.index, columns=cols))
        b_runs = pd.concat(b_runs_parts) if b_runs_parts else empty_runs
        tracker.observe(build_jobs, b_runs)

    out = pd.concat(blocks).reindex(runs.index) if blocks else pd.DataFrame(columns=cols)
    out.insert(0, "test_id", runs["test_id"])
    out.insert(0, "job_id", runs["job_id"])
    return out
