"""The recorded dataset version must match what the fetch script downloads.

A results table citing one dataset release while the archive on disk is another
is an unanswerable viva question, so the version, record, archive name and MD5
live in configs/projects.yaml and are checked against scripts/fetch_rtptorrent.sh.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "projects.yaml"
FETCH = ROOT / "scripts" / "fetch_rtptorrent.sh"


def test_config_records_dataset_version():
    cfg = yaml.safe_load(CONFIG.read_text())
    for key in ("dataset_version", "dataset_zenodo_record", "dataset_archive", "dataset_md5"):
        assert cfg.get(key), f"configs/projects.yaml is missing {key}"
    assert cfg["dataset_version"] == "1.0"          # AGENTS.md: the version the paper cites
    assert cfg["dataset_zenodo_record"] == 3712290
    assert re.fullmatch(r"[0-9a-f]{32}", cfg["dataset_md5"])


def test_fetch_script_default_matches_config():
    cfg = yaml.safe_load(CONFIG.read_text())
    script = FETCH.read_text()

    # the script's default branch (VERSION=v1) must point at the configured release
    default = re.search(r'VERSION="\$\{VERSION:-(\w+)\}"', script)
    assert default and default.group(1) == "v1"

    block = script.split("  v1)")[1].split(";;")[0]
    assert f"REC={cfg['dataset_zenodo_record']}" in block
    assert f"FILE={cfg['dataset_archive']}" in block
    assert f"MD5={cfg['dataset_md5']}" in block

    # the fallback release is still reachable but must not be the default
    assert "v09)" in script
    assert "977d338cf061f0a79801f0c9bf942555" in script
    assert cfg["dataset_md5"] not in script.split("  v09)")[1].split(";;")[0]
