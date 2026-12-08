"""Gate 1 numbers, and the Phase 1 scripts end to end on a tiny RTPTorrent-shaped project with a real repo."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from tcp.ingest.join_report import date_order_share, gate1_checks, gate1_metrics, render_markdown

ROOT = Path(__file__).resolve().parents[1]
BUILDS_OK = {"agreement": 1.0, "split_builds": 0, "merged_builds": 0}


def test_date_order_share():
    assert date_order_share([1, 2, 2, 5]) == 1.0
    assert date_order_share([1, 3, 2, 4, 5]) == pytest.approx(0.75)  # one of four steps goes back
    assert math.isnan(date_order_share([7]))


def tables():
    jobs = pd.DataFrame(
        {
            "job_id": [1, 2, 3, 4],
            "build_id": [1, 1, 3, 4],
            "changed_files": [["a"], ["a"], [], ["b"]],
            "has_failure": [True, False, True, True],
            "is_offender": [True, False, False, True],
            "is_pr": [False, False, True, False],
            "n_tests": [20, 22, 30, 18],
        }
    )
    runs = pd.DataFrame({"test_id": ["A", "B", "C", "A", "D"], "duration_s": [1.0, 10.0, 0.01, 1.0, 100.0]})
    return jobs, runs


def test_metrics_and_checks():
    jobs, runs = tables()
    m = gate1_metrics(
        jobs,
        runs,
        raw_jobs=5,
        commits_total=40,
        commits_missing=1,
        date_order=0.95,
        positive_durations=0.9,
        builds_check=BUILDS_OK,
    )
    assert m["jobs_kept"] == pytest.approx(0.8)
    assert m["jobs_per_build"] == pytest.approx(4 / 3)
    assert m["commits_in_repo"] == pytest.approx(0.975)
    assert m["jobs_with_diff"] == pytest.approx(0.75)
    assert (m["failing_jobs"], m["failing_offenders"], m["pr_jobs"]) == (3, 2, 1)
    assert m["median_tests_per_job"] == 21
    assert m["positive_durations"] == pytest.approx(0.9)
    assert m["runs_above_floor"] == pytest.approx(0.8)
    checks = gate1_checks(m)
    assert checks["split_builds"]
    assert checks["commits_in_repo"] and checks["jobs_with_diff"] and checks["commit_date_order"]
    assert not checks["failing_jobs"]  # 3 < 100
    m["commit_date_order"] = float("nan")
    assert not gate1_checks(m)["commit_date_order"]  # unknown never passes
    m["split_builds"] = 1
    assert not gate1_checks(m)["split_builds"]  # one leaky build fails the gate


def test_markdown_marks_failures():
    jobs, runs = tables()
    m = gate1_metrics(
        jobs,
        runs,
        raw_jobs=5,
        commits_total=4,
        commits_missing=0,
        date_order=1.0,
        positive_durations=1.0,
        builds_check=BUILDS_OK,
    )
    md = render_markdown({"Demo": m}, notes=["a note"])
    assert "| failing jobs | >= 100 | 3 **FAIL** |" in md
    assert "| **Gate 1** | all | **fail** |" in md
    assert "- a note" in md


# --- end to end: extract layout -> build_data.py -> join_report.py --------------------------------


def git(repo: Path, *args: str) -> str:
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env={**os.environ, **env}
    ).stdout.strip()


@pytest.fixture()
def project(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "-q", "-b", "main")
    shas = []
    for i, name in enumerate(["src/A.java", "src/B.java", "src/A.java"]):
        f = work / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"v{i}\n")
        git(work, "add", "-A")
        git(work, "commit", "-q", "-m", f"c{i}", "--date", f"2015-01-0{i + 1}T00:00:00")
        shas.append(git(work, "rev-parse", "HEAD"))

    raw = tmp_path / "raw"
    folder = raw / "acme@Demo"
    (folder / "baseline").mkdir(parents=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(work), str(raw / "repo" / "acme@Demo")], check=True)
    pd.DataFrame(
        {
            "travisJobId": [11, 11, 21, 22, 31],
            "testName": ["pkg.ATest", "pkg.BTest", "pkg.ATest", "pkg.ATest", "pkg.BTest"],
            "index": [0, 1, 0, 0, 0],
            "duration": [1.0, 2.0, 1.5, 1.4, 3.0],
            "count": [3, 2, 3, 3, 2],
            "failures": [0, 1, 0, 0, 0],
            "errors": [0, 0, 0, 0, 1],
            "skipped": [0, 0, 0, 0, 0],
        }
    ).to_csv(folder / "acme@Demo.csv", index=False)
    pd.DataFrame(
        {
            "tr_job_id": [11, 21, 21, 22, 22, 31],
            "git_commit_id": [shas[0], shas[0], shas[1], shas[0], shas[1], shas[2]],
        }
    ).to_csv(raw / "tr_all_built_commits.csv", index=False)
    pd.DataFrame({"sha": shas, "name": ["src/A.java", "src/B.java", "src/A.java"]}).to_csv(
        folder / "acme@Demo-patches.csv", index=False
    )
    pd.DataFrame({"tr_job_id": [11]}).to_csv(folder / "acme@Demo-offenders.csv", index=False)
    (folder / "acme@Demo-pr.csv").write_text("tr_job_id\n")  # no pull-request jobs
    pd.DataFrame({"travisBuildId": [20, 20], "travisJobId": [21, 22]}).to_csv(
        folder / "baseline" / "Demo@untreated.csv", index=False
    )
    config = tmp_path / "projects.yaml"
    config.write_text("projects:\n  dev: Demo\n")
    return tmp_path, raw, config, shas


def run_script(name: str, *args: str) -> str:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *args], check=True, capture_output=True, text=True
    ).stdout


def test_build_data_and_join_report_end_to_end(project):
    tmp, raw, config, shas = project
    common = ["--raw", str(raw), "--interim", str(tmp / "interim"), "--config", str(config)]
    run_script("build_data.py", *common, "--out", str(tmp / "processed"))

    jobs = pd.read_parquet(tmp / "processed" / "Demo" / "jobs.parquet").set_index("job_id")
    assert jobs.index.tolist() == [11, 21, 22, 31]
    assert jobs["build_id"].tolist() == [11, 21, 21, 31]  # 21 and 22 built the same commits
    assert jobs.loc[21, "commit_sha"] == shas[1]  # head of the two commits, from Git
    assert list(jobs.loc[21, "changed_files"]) == ["src/A.java", "src/B.java"]
    assert jobs.loc[21, "lines_added"] == 2  # one line in each commit
    meta = json.loads((tmp / "interim" / "Demo_ingest.json").read_text())
    assert meta == {
        "project": "Demo",
        "raw_jobs": 4,
        "commits_total": 3,
        "commits_missing": 0,
        "multi_commit_jobs": 2,
    }

    report = tmp / "results" / "phase1_join_report.md"
    run_script("join_report.py", *common, "--processed", str(tmp / "processed"), "--out", str(report))
    md = report.read_text()
    assert "| commits found in repo | >= 95% | 100.0% pass |" in md
    assert "| sampled jobs in commit-date order | >= 90% | 100.0% pass |" in md
    assert "| inferred builds matching Travis build ids | 100.0% |" in md
    assert "| Travis builds split by the inference | <= 0 | 0 pass |" in md
    assert (tmp / "results" / "phase1_join_report.csv").exists()
