"""Pick and unpack the parts of the RTPTorrent v1.0 archive this project uses.

The archive (rtp-torrent-v1.zip, about 6.5 GB unpacked) is laid out as:

    MSR2/readme.md
    MSR2/tr_all_built_commits.csv              tr_job_id, git_commit_id (n:m, all projects)
    MSR2/<user>@<project>/<user>@<project>.csv test-class results per job
    MSR2/<user>@<project>/<user>@<project>-patches.csv, -offenders.csv, -pr.csv
    MSR2/<user>@<project>/baseline/<project>@<strategy>.csv
    MSR2/repo/<user>@<project>/                bare Git repository

`select_members` keeps, for the chosen projects, their CSVs, baselines and repository, plus the shared
files; with `survey_all` it also keeps every other project's main CSV so `make survey` can compare
all projects. The authors' extra experiment folders (okhttp's matrix-* runs) and .DS_Store files are
skipped. Members are written under the output folder without the leading `MSR2/`.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

ROOT = "MSR2"
SHARED = ("readme.md", "tr_all_built_commits.csv")
# Too large to load for a quick survey (1.3 GB CSV); the TCPFramework study also excluded it for memory.
SURVEY_SKIP = frozenset({"SonarSource@sonarqube"})


def project_folders(names: Iterable[str]) -> list[str]:
    """All `<user>@<project>` folder names in the archive."""
    out = set()
    for name in names:
        parts = PurePosixPath(name).parts
        if len(parts) >= 2 and parts[0] == ROOT and "@" in parts[1]:
            out.add(parts[1])
    return sorted(out)


def resolve_projects(wanted: Iterable[str], folders: Iterable[str]) -> dict[str, str]:
    """Map short names from configs/projects.yaml (e.g. 'okhttp') to archive folders ('square@okhttp')."""
    by_short = {f.split("@", 1)[1].lower(): f for f in folders}
    out, missing = {}, []
    for name in wanted:
        folder = by_short.get(name.lower())
        if folder is None:
            missing.append(name)
        else:
            out[name] = folder
    if missing:
        raise KeyError(f"projects {missing} not in the archive; available: {sorted(by_short)}")
    return out


def _keep_project_file(rel: PurePosixPath) -> bool:
    """Files inside MSR2/<folder>/ that belong to a selected project."""
    parts = rel.parts
    if parts[-1] == ".DS_Store":
        return False
    if len(parts) == 1:  # top level of the project folder: main, patches, offenders, pr, job-commits CSVs
        return parts[0].endswith(".csv")
    return parts[0] == "baseline" and len(parts) == 2 and parts[1].endswith(".csv")


def select_members(
    names: Iterable[str],
    projects: Iterable[str],
    survey_all: bool = True,
    survey_skip: frozenset[str] = SURVEY_SKIP,
) -> list[str]:
    """Archive member names to extract, in archive order. Files only, except inside repositories: a bare
    Git repository needs its empty folders too (git does not recognise a folder without `refs/`)."""
    names = list(names)
    folders = set(resolve_projects(projects, project_folders(names)).values())
    keep = []
    for name in names:
        parts = PurePosixPath(name).parts
        if name.endswith("/"):
            if len(parts) >= 3 and parts[:2] == (ROOT, "repo") and parts[2] in folders:
                keep.append(name)
            continue
        if len(parts) < 2 or parts[0] != ROOT:
            continue
        if len(parts) == 2:
            if parts[1] in SHARED:
                keep.append(name)
        elif parts[1] == "repo":
            if len(parts) >= 4 and parts[2] in folders and parts[-1] != ".DS_Store":
                keep.append(name)
        elif parts[1] in folders:
            if _keep_project_file(PurePosixPath(*parts[2:])):
                keep.append(name)
        elif survey_all and parts[1] not in survey_skip and len(parts) == 3 and parts[2] == f"{parts[1]}.csv":
            keep.append(name)
    return keep


def extract(archive: Path, out_dir: Path, members: Iterable[str]) -> tuple[int, int]:
    """Write members under out_dir (without the MSR2/ prefix). Files already there with the same size are
    skipped, so an interrupted run can be repeated. Returns (written, skipped)."""
    written = skipped = 0
    out_root = out_dir.resolve()
    with zipfile.ZipFile(archive) as z:
        for name in members:
            info = z.getinfo(name)
            target = (out_dir / PurePosixPath(name).relative_to(ROOT)).resolve()
            if out_root not in target.parents:
                raise ValueError(f"refusing to write outside {out_dir}: {name}")
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == info.file_size:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            written += 1
    return written, skipped
