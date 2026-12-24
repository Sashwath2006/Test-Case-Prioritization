"""OSS-mode persistent state: accumulate CI history and rank tests for the next build.

This module bridges the academic core (FusionRanker, FailureModel, TestChange, TestCost)
and the community-facing CLI / pytest plugin.  It stores a growing history of CI jobs +
test results on disk and provides two operations:

- :meth:`OSSState.observe` — ingest a completed CI run into the history.
- :meth:`OSSState.rank` — score and rank test IDs for the upcoming build.

Disk layout::

    .tcp/
      config.yaml         ← project name, granularity, signal weights
      jobs.parquet        ← accumulated jobs (common schema)
      test_runs.parquet   ← accumulated test runs (common schema)
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from tcp.core.fusion.engine import FusionRanker, FusionWeights
from tcp.core.models.failure_model import FailureModel
from tcp.core.schema import MIN_DURATION_S
from tcp.core.signals.change import TestChange
from tcp.core.signals.cost import TestCost

_STATE_VERSION = 1
_JOBS_FILE = "jobs.parquet"
_RUNS_FILE = "test_runs.parquet"
_CONFIG_FILE = "config.yaml"

DEFAULT_WEIGHTS = FusionWeights(alpha=1.0, beta=0.5, gamma=0.25, eps=1e-3)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class OSSConfig:
    """Persistent configuration for one TCP-managed project."""

    project: str = "default"
    test_id_level: str = "class"  # "class" or "method"
    state_version: int = _STATE_VERSION
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.25
    eps: float = 1e-3

    @property
    def weights(self) -> FusionWeights:
        return FusionWeights(alpha=self.alpha, beta=self.beta, gamma=self.gamma, eps=self.eps)

    def to_dict(self) -> dict:
        return {
            "project": self.project,
            "test_id_level": self.test_id_level,
            "state_version": self.state_version,
            "weights": {
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "eps": self.eps,
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> OSSConfig:
        w = d.get("weights", {})
        return cls(
            project=d.get("project", "default"),
            test_id_level=d.get("test_id_level", "class"),
            state_version=d.get("state_version", _STATE_VERSION),
            alpha=float(w.get("alpha", 1.0)),
            beta=float(w.get("beta", 0.5)),
            gamma=float(w.get("gamma", 0.25)),
            eps=float(w.get("eps", 1e-3)),
        )


# ---------------------------------------------------------------------------
# Git helpers
# ---------------------------------------------------------------------------


def get_git_info(repo_dir: Path | None = None) -> dict:
    """Auto-detect current commit SHA, parent SHA, and changed files from Git.

    Returns an empty dict if the directory is not a Git repo or git is unavailable.
    """
    cwd = str(repo_dir or Path.cwd())
    try:
        sha = (
            subprocess.check_output(
                ["git", "-C", cwd, "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )

        parent_lines = subprocess.run(
            ["git", "-C", cwd, "rev-parse", "HEAD~1"],
            capture_output=True,
        )
        parent_sha: str | None = (
            parent_lines.stdout.decode().strip() if parent_lines.returncode == 0 else None
        )

        diff_base = parent_sha if parent_sha else "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # empty tree
        changed_out = (
            subprocess.check_output(
                ["git", "-C", cwd, "diff", "--name-only", diff_base, sha],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        changed_files = [f for f in changed_out.splitlines() if f]

        numstat_out = (
            subprocess.check_output(
                ["git", "-C", cwd, "diff", "--numstat", diff_base, sha],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
        added = deleted = 0
        for line in numstat_out.splitlines():
            parts = line.split("\t")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                added += int(parts[0])
                deleted += int(parts[1])

        return {
            "commit_sha": sha,
            "parent_sha": parent_sha,
            "changed_files": changed_files,
            "lines_added": added,
            "lines_deleted": deleted,
        }
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
        return {}


# ---------------------------------------------------------------------------
# Empty schema DataFrames
# ---------------------------------------------------------------------------


def _empty_jobs() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "project",
            "job_id",
            "build_id",
            "build_seq",
            "seq",
            "commit_sha",
            "commit_shas",
            "parent_sha",
            "changed_files",
            "lines_added",
            "lines_deleted",
            "n_tests",
            "has_failure",
            "is_offender",
            "is_pr",
        ]
    )


def _empty_runs() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["job_id", "test_id", "orig_index", "methods_run", "failed", "skipped", "duration_s"]
    )


# ---------------------------------------------------------------------------
# OSSState
# ---------------------------------------------------------------------------


class OSSState:
    """Persistent state for the OSS TCP ranking workflow.

    Example::

        state = OSSState.load(".tcp/")

        # After a CI run completes, ingest its XML reports:
        from tcp.ingest.junit_xml import parse_report_dir
        records = parse_report_dir("./test-results/")
        state.observe(records, commit_sha="abc123", changed_files=["src/Foo.java"])
        state.save()

        # Before the next CI run, rank the tests:
        ranked = state.rank(all_test_ids, commit_sha="def456", changed_files=["src/Bar.java"])
        # → list[str] in priority order (most likely to fail first)
    """

    def __init__(self, history_dir: Path | str, config: OSSConfig | None = None) -> None:
        self.history_dir = Path(history_dir)
        self.config = config or OSSConfig()
        self._jobs: pd.DataFrame = _empty_jobs()
        self._runs: pd.DataFrame = _empty_runs()
        self._dirty = False

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    @classmethod
    def init(cls, history_dir: Path | str, *, project: str = "default", **kwargs) -> OSSState:
        """Create a fresh state directory and return a new :class:`OSSState`.

        Args:
            history_dir: Directory to initialise (created if absent).
            project: Project name stored in ``config.yaml``.
            **kwargs: Extra :class:`OSSConfig` fields (``test_id_level``, ``alpha``, …).
        """
        d = Path(history_dir)
        d.mkdir(parents=True, exist_ok=True)
        config = OSSConfig(project=project, **kwargs)
        state = cls(d, config)
        state.save()
        return state

    @classmethod
    def load(cls, history_dir: Path | str) -> OSSState:
        """Load an existing state from ``history_dir``, or return a fresh state.

        Does not raise if the directory does not exist yet — returns an empty state.
        """
        d = Path(history_dir)
        config = OSSConfig()
        config_path = d / _CONFIG_FILE
        if config_path.exists():
            with open(config_path) as f:
                raw = yaml.safe_load(f) or {}
            config = OSSConfig.from_dict(raw)

        state = cls(d, config)
        jobs_path = d / _JOBS_FILE
        runs_path = d / _RUNS_FILE
        if jobs_path.exists() and runs_path.exists():
            state._jobs = pd.read_parquet(jobs_path)
            state._runs = pd.read_parquet(runs_path)
        return state

    def save(self) -> None:
        """Persist config and history DataFrames to ``history_dir``."""
        self.history_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.history_dir / _CONFIG_FILE
        with open(config_path, "w") as f:
            yaml.safe_dump(self.config.to_dict(), f, default_flow_style=False)
        if not self._jobs.empty:
            self._jobs.to_parquet(self.history_dir / _JOBS_FILE, index=False)
            self._runs.to_parquet(self.history_dir / _RUNS_FILE, index=False)
        self._dirty = False

    @property
    def n_builds(self) -> int:
        """Number of builds in the history."""
        return int(self._jobs["build_seq"].nunique()) if not self._jobs.empty else 0

    @property
    def n_tests_seen(self) -> int:
        """Number of unique test IDs seen across all historical builds."""
        return int(self._runs["test_id"].nunique()) if not self._runs.empty else 0

    # ------------------------------------------------------------------
    # Observe
    # ------------------------------------------------------------------

    def observe(
        self,
        records: list[dict],
        *,
        commit_sha: str = "",
        parent_sha: str | None = None,
        changed_files: list[str] | None = None,
        lines_added: int = 0,
        lines_deleted: int = 0,
        is_pr: bool = False,
    ) -> None:
        """Ingest a completed CI run into the history.

        Args:
            records: Test records from :func:`~tcp.ingest.junit_xml.parse_report_dir`,
                     :func:`~tcp.ingest.pytest_json.parse_report_log`, or
                     :func:`~tcp.ingest.generic_csv.parse_csv`.
            commit_sha: Git SHA of the commit that was tested.
            parent_sha: SHA of the parent commit (improves change signal).
            changed_files: Files changed in this commit (improves change signal).
            lines_added: Lines added in this commit.
            lines_deleted: Lines deleted in this commit.
            is_pr: Whether this was a pull-request build.
        """
        if not records:
            return

        next_seq = int(self._jobs["seq"].max()) + 1 if not self._jobs.empty else 0
        next_job_id = int(self._jobs["job_id"].max()) + 1 if not self._jobs.empty else 1
        effective_sha = commit_sha or f"build_{next_seq}"

        jobs_row = {
            "project": self.config.project,
            "job_id": next_job_id,
            "build_id": next_job_id,
            "build_seq": next_seq,
            "seq": next_seq,
            "commit_sha": effective_sha,
            "commit_shas": [effective_sha],
            "parent_sha": parent_sha,
            "changed_files": changed_files or [],
            "lines_added": lines_added,
            "lines_deleted": lines_deleted,
            "n_tests": len(records),
            "has_failure": any(r["failed"] for r in records),
            "is_offender": False,
            "is_pr": is_pr,
        }
        new_jobs = pd.DataFrame([jobs_row]).astype({"parent_sha": object})

        runs_rows = [
            {
                "job_id": next_job_id,
                "test_id": r["test_id"],
                "orig_index": k,
                "methods_run": int(r.get("methods_run", 1)),
                "failed": bool(r["failed"]),
                "skipped": bool(r["skipped"]),
                "duration_s": float(max(r.get("duration_s", MIN_DURATION_S), MIN_DURATION_S)),
            }
            for k, r in enumerate(records)
        ]
        new_runs = pd.DataFrame(runs_rows)

        if self._jobs.empty:
            self._jobs = new_jobs
            self._runs = new_runs
        else:
            self._jobs = pd.concat([self._jobs, new_jobs], ignore_index=True)
            self._runs = pd.concat([self._runs, new_runs], ignore_index=True)

        self._dirty = True

    # ------------------------------------------------------------------
    # Rank
    # ------------------------------------------------------------------

    def rank(
        self,
        test_ids: list[str],
        *,
        commit_sha: str = "",
        changed_files: list[str] | None = None,
    ) -> list[str]:
        """Return ``test_ids`` in predicted priority order (most likely to fail first).

        If there is no history, returns ``test_ids`` unchanged (safe first-run behaviour).

        The ranker replays the full accumulated history to warm up the internal models,
        then scores ``test_ids`` for a synthetic "next build" job.

        Args:
            test_ids: The test IDs to rank (any strings the adapters produced).
            commit_sha: Optional current commit SHA (improves change-relevance signal).
            changed_files: Optional files changed in this commit.

        Returns:
            ``test_ids`` reordered by descending failure probability score.
            New tests not seen in history are ranked last (cold-start behaviour).
        """
        if not test_ids:
            return []
        if self._jobs.empty:
            return list(test_ids)

        next_seq = int(self._jobs["seq"].max()) + 1
        next_job_id = int(self._jobs["job_id"].max()) + 1
        effective_sha = commit_sha or f"build_{next_seq}"

        job_meta: dict = {
            "project": self.config.project,
            "job_id": next_job_id,
            "build_id": next_job_id,
            "build_seq": next_seq,
            "seq": next_seq,
            "commit_sha": effective_sha,
            "commit_shas": [effective_sha],
            "parent_sha": None,
            "changed_files": changed_files or [],
            "lines_added": 0,
            "lines_deleted": 0,
            "n_tests": len(test_ids),
            "is_pr": False,
        }

        tests_df = pd.DataFrame({"test_id": test_ids, "orig_index": range(len(test_ids))})

        ranker = FusionRanker(
            name="p_r_c",
            weights=self.config.weights,
            # The evaluated setting (configs/experiments/e2.yaml, e4.yaml, e7.yaml).
            failure_model=FailureModel(retrain_every=50, min_failures=10),
            change_signal=TestChange(),
            cost_signal=TestCost(),
        )

        # Replay history in build order to warm up the internal models
        jobs_sorted = self._jobs.sort_values(["build_seq", "job_id"])
        empty_runs = self._runs.iloc[:0]

        for _b_seq, build_jobs in jobs_sorted.groupby("build_seq", sort=True):
            job_ids_in_build = build_jobs["job_id"].tolist()
            b_runs = self._runs[self._runs["job_id"].isin(job_ids_in_build)]
            ranker.observe(build_jobs, b_runs if not b_runs.empty else empty_runs)

        order: np.ndarray = ranker.order(job_meta, tests_df)
        return [test_ids[int(i)] for i in order]
