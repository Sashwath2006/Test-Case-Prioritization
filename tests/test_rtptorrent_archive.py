"""Archive selection and extraction on a tiny fake RTPTorrent zip with the real layout."""

import zipfile

import pytest

from tcp.ingest.rtptorrent_archive import extract, project_folders, resolve_projects, select_members

LAYOUT = [
    "MSR2/",
    "MSR2/readme.md",
    "MSR2/tr_all_built_commits.csv",
    "MSR2/square@okhttp/",
    "MSR2/square@okhttp/.DS_Store",
    "MSR2/square@okhttp/square@okhttp.csv",
    "MSR2/square@okhttp/square@okhttp-patches.csv",
    "MSR2/square@okhttp/square@okhttp-offenders.csv",
    "MSR2/square@okhttp/okhttp-job-commits.csv",
    "MSR2/square@okhttp/baseline/okhttp@recently-failed.csv",
    "MSR2/square@okhttp/matrix-unit/run-1.csv",
    "MSR2/DSpace@DSpace/DSpace@DSpace.csv",
    "MSR2/DSpace@DSpace/DSpace@DSpace-patches.csv",
    "MSR2/SonarSource@sonarqube/SonarSource@sonarqube.csv",
    "MSR2/repo/",
    "MSR2/repo/square@okhttp/",
    "MSR2/repo/square@okhttp/refs/",
    "MSR2/repo/square@okhttp/refs/heads/",
    "MSR2/repo/square@okhttp/HEAD",
    "MSR2/repo/square@okhttp/objects/pack/p.pack",
    "MSR2/repo/DSpace@DSpace/HEAD",
]


def test_folders_and_short_names():
    folders = project_folders(LAYOUT)
    assert folders == ["DSpace@DSpace", "SonarSource@sonarqube", "square@okhttp"]
    assert resolve_projects(["OkHttp"], folders) == {"OkHttp": "square@okhttp"}
    with pytest.raises(KeyError, match="cloudify"):
        resolve_projects(["cloudify"], folders)


def test_selection_keeps_what_the_project_uses():
    keep = set(select_members(LAYOUT, ["okhttp"]))
    assert keep == {
        "MSR2/readme.md",
        "MSR2/tr_all_built_commits.csv",
        "MSR2/square@okhttp/square@okhttp.csv",
        "MSR2/square@okhttp/square@okhttp-patches.csv",
        "MSR2/square@okhttp/square@okhttp-offenders.csv",
        "MSR2/square@okhttp/okhttp-job-commits.csv",
        "MSR2/square@okhttp/baseline/okhttp@recently-failed.csv",
        "MSR2/repo/square@okhttp/",
        "MSR2/repo/square@okhttp/refs/",
        "MSR2/repo/square@okhttp/refs/heads/",
        "MSR2/repo/square@okhttp/HEAD",
        "MSR2/repo/square@okhttp/objects/pack/p.pack",
        "MSR2/DSpace@DSpace/DSpace@DSpace.csv",  # survey only: main CSV, no patches, no repo
    }


def test_selection_without_survey_skips_other_projects():
    keep = select_members(LAYOUT, ["okhttp"], survey_all=False)
    assert not any("DSpace" in m or "sonarqube" in m for m in keep)


def test_extract_strips_prefix_and_resumes(tmp_path):
    archive = tmp_path / "fake.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in LAYOUT:
            z.writestr(name, "" if name.endswith("/") else f"content of {name}\n")
    out = tmp_path / "rtptorrent"
    members = select_members(LAYOUT, ["okhttp"])
    files = [m for m in members if not m.endswith("/")]
    written, skipped = extract(archive, out, members)
    assert (written, skipped) == (len(files), 0)
    assert (
        (out / "square@okhttp" / "square@okhttp.csv").read_text().startswith("content of MSR2/square@okhttp")
    )
    assert (out / "repo" / "square@okhttp" / "objects" / "pack" / "p.pack").exists()
    assert (out / "repo" / "square@okhttp" / "refs" / "heads").is_dir()  # empty folders git needs
    assert not (out / "square@okhttp" / "matrix-unit").exists()
    dirs = sum(m.endswith("/") for m in members)
    assert extract(archive, out, members) == (0, len(members) - dirs)  # second run skips every file
