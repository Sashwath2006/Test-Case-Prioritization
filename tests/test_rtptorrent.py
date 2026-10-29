import pandas as pd

from tcp.ingest.rtptorrent import resolve_columns, to_test_runs


def test_aliases_and_rules():
    raw = pd.DataFrame({
        "travisJobId": [1, 1, 1],
        "testName": ["A", "B", "C"],
        "index": [0, 1, 2],
        "duration": [0.0, -0.2, 2.5],
        "count": [3, 2, 1],
        "failures": [0, 1, 0],
        "errors": [0, 0, 0],
        "skipped": [0, 0, 1],
    })
    df = resolve_columns(raw, ["job_id", "test", "index", "duration", "count", "failures", "errors", "skipped"])
    runs = to_test_runs(df)
    assert runs["failed"].tolist() == [False, True, False]
    assert runs["skipped"].tolist() == [False, False, True]
    assert runs["duration_s"].min() == 0.01
