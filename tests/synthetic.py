"""Synthetic projects in the common schema, for harness and ranker tests."""

import numpy as np
import pandas as pd

PASS, FAIL = False, True


def make_project(builds, offenders=()):
    """builds: a list of builds; a build is a list of jobs; a job is a list of (test, failed, duration)
    in original order. Job ids count up from 1000 with a gap of 10 between builds."""
    jobs, runs = [], []
    job_id, seq = 1000, 0
    for b, build in enumerate(builds):
        build_id = job_id
        for tests in build:
            jobs.append(
                {
                    "project": "demo",
                    "job_id": job_id,
                    "build_id": build_id,
                    "build_seq": b,
                    "seq": seq,
                    "commit_sha": f"c{b}",
                    "commit_shas": [f"c{b}"],
                    "parent_sha": None,
                    "changed_files": [],
                    "lines_added": 0,
                    "lines_deleted": 0,
                    "n_tests": len(tests),
                    "has_failure": any(f for _, f, _ in tests),
                    "is_offender": job_id in offenders,
                    "is_pr": False,
                }
            )
            for k, (t, f, d) in enumerate(tests):
                runs.append(
                    {
                        "job_id": job_id,
                        "test_id": t,
                        "orig_index": k,
                        "methods_run": 1,
                        "failed": f,
                        "skipped": False,
                        "duration_s": d,
                    }
                )
            job_id += 1
            seq += 1
        job_id += 10
    jobs = pd.DataFrame(jobs).astype({"parent_sha": object})
    return jobs, pd.DataFrame(runs)


def job(*verdicts, durations=None):
    """A job over tests T0, T1, ... with the given verdicts (1 s each unless given)."""
    durations = durations or [1.0] * len(verdicts)
    return [(f"T{k}", f, d) for k, (f, d) in enumerate(zip(verdicts, durations, strict=True))]


TESTS = [f"T{k}" for k in range(8)]


def random_project(seed=0, n_builds=12):
    """Builds of 1-3 sibling jobs over 8 tests; each job runs a random subset of 6+ tests."""
    rng = np.random.default_rng(seed)
    builds = []
    for _ in range(n_builds):
        build = []
        for _ in range(rng.integers(1, 4)):
            tests = sorted(rng.choice(TESTS, size=rng.integers(6, 9), replace=False))
            build.append([(t, bool(rng.random() < 0.3), float(rng.integers(1, 9))) for t in tests])
        builds.append(build)
    return make_project(builds)
