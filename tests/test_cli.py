"""Tests for the `tcp rank` CLI command and strict anti-leakage replay."""

from __future__ import annotations

import json

import pandas as pd

from synthetic import job, make_project
from tcp.core.fusion.engine import FusionWeights
from tcp.integrations.cli import load_project_weights, main, rank_build


def test_rank_build_does_not_leak_target_or_future_builds():
    builds = [
        [job(True, False, False, False, False, False, durations=[1.0, 5.0, 2.0, 2.0, 2.0, 2.0])],
        [job(False, True, False, False, False, False, durations=[1.0, 5.0, 2.0, 2.0, 2.0, 2.0])],
        [
            job(False, False, True, False, False, False, durations=[1.0, 5.0, 2.0, 2.0, 2.0, 2.0]),
            job(False, False, False, True, False, False, durations=[1.0, 5.0, 2.0, 2.0, 2.0, 2.0]),
        ],
    ]
    jobs, runs = make_project(builds)
    target_build_id = int(jobs.loc[jobs["build_seq"] == 1, "build_id"].iloc[0])
    weights = FusionWeights(alpha=1.0, beta=0.5, gamma=0.5, eps=1e-3)

    res1 = rank_build(
        "demo",
        target_build_id,
        jobs=jobs,
        runs=runs,
        weights=weights,
        fm_cfg={"retrain_every": 2, "min_failures": 2},
    )

    # Flip verdicts in target build and future build -> must NOT change target build's ranking
    mutated_runs = runs.copy()
    later_mask = mutated_runs["job_id"].isin(jobs.loc[jobs["build_seq"] >= 1, "job_id"])
    mutated_runs.loc[later_mask, "failed"] = ~mutated_runs.loc[later_mask, "failed"]
    mutated_runs.loc[later_mask, "duration_s"] = 99.0

    res2 = rank_build(
        "demo",
        target_build_id,
        jobs=jobs,
        runs=mutated_runs,
        weights=weights,
        fm_cfg={"retrain_every": 2, "min_failures": 2},
    )
    assert [t.to_dict() for t in res1["jobs"][0]["tests"]] == [t.to_dict() for t in res2["jobs"][0]["tests"]]


def test_cli_main_text_and_json_multi_job_and_top_n(tmp_path, capsys):
    builds = [
        [job(True, False, False, False, False, False)],
        [
            job(False, True, False, False, False, False),
            job(False, False, True, False, False, False),
        ],
    ]
    jobs, runs = make_project(builds)
    jobs["changed_files"] = [["src/Shared.java"] for _ in range(len(jobs))]

    proc_dir = tmp_path / "processed" / "demo"
    proc_dir.mkdir(parents=True)
    jobs.to_parquet(proc_dir / "jobs.parquet", index=False)
    runs.to_parquet(proc_dir / "test_runs.parquet", index=False)

    weights_csv = tmp_path / "weights.csv"
    pd.DataFrame(
        [{"project": "demo", "ranker": "p_r_c", "alpha": 1.0, "beta": 1.0, "gamma": 0.5, "eps": 1e-3}]
    ).to_csv(weights_csv, index=False)

    w, src = load_project_weights("demo", weights_csv)
    assert src == "tuned" and w.beta == 1.0

    build1_id = int(jobs.loc[jobs["build_seq"] == 1, "build_id"].iloc[0])
    second_job_id = int(jobs.loc[jobs["build_seq"] == 1, "job_id"].iloc[1])

    rc = main(
        [
            "rank",
            "--project",
            "demo",
            "--build",
            str(build1_id),
            "--top",
            "3",
            "--processed",
            str(tmp_path / "processed"),
            "--raw",
            str(tmp_path / "raw"),
            "--interim",
            str(tmp_path / "interim"),
            "--weights",
            str(weights_csv),
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "Project: demo" in out_text
    assert out_text.count("Job ") == 2  # both sibling jobs in build 1

    rc_json = main(
        [
            "rank",
            "--project",
            "demo",
            "--build",
            str(build1_id),
            "--job",
            str(second_job_id),
            "--top",
            "2",
            "--json",
            "--processed",
            str(tmp_path / "processed"),
            "--raw",
            str(tmp_path / "raw"),
            "--interim",
            str(tmp_path / "interim"),
            "--weights",
            str(weights_csv),
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"] == "demo"
    assert len(payload["jobs"]) == 1
    assert payload["jobs"][0]["job_id"] == second_job_id
    assert len(payload["jobs"][0]["tests"]) == 2
    assert "reason" in payload["jobs"][0]["tests"][0]
