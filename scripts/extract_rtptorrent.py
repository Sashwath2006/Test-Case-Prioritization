"""Unpack the parts of rtp-torrent-v1.zip this project uses into data/raw/rtptorrent/.

Usage:
  python scripts/extract_rtptorrent.py                 # projects from configs/projects.yaml
  python scripts/extract_rtptorrent.py --no-survey-all # skip the other projects' main CSVs

Safe to re-run: files already extracted with the right size are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcp.ingest.rtptorrent_archive import extract, select_members  # noqa: E402


def configured_projects(config: Path) -> list[str]:
    cfg = yaml.safe_load(config.read_text())["projects"]
    names = [cfg["dev"], *cfg.get("main", []), *cfg.get("backups", [])]
    return list(dict.fromkeys(names))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, default=ROOT / "data/raw/rtp-torrent-v1.zip")
    ap.add_argument("--out", type=Path, default=ROOT / "data/raw/rtptorrent")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/projects.yaml")
    ap.add_argument("--projects", nargs="*", help="override the projects from the config")
    ap.add_argument("--no-survey-all", action="store_true", help="only the chosen projects' files")
    args = ap.parse_args()

    import zipfile

    projects = args.projects or configured_projects(args.config)
    with zipfile.ZipFile(args.archive) as z:
        names = z.namelist()
    members = select_members(names, projects, survey_all=not args.no_survey_all)
    print(f"projects: {', '.join(projects)}; {len(members)} files to unpack into {args.out}")
    written, skipped = extract(args.archive, args.out, members)
    print(f"done: {written} written, {skipped} already there")


if __name__ == "__main__":
    main()
